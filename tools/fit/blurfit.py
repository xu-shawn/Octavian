#!/usr/bin/env python3
"""The anywhere scan's coarse terms with a blur each, fitted to where the large patches are. Input: tools/fit/patchfit's table with widths
(every octave at the patches' centres and at random places of the same worlds, as a Gaussian of each width sees it). The scan keeps the
top ~3e-4 of a world, so a set of weights w is judged by its recall: the share of the patches above the random places' mean + 3.4 standard
deviations. For a set of (octave, width) terms the best linear score with unequal scatters is w = (s A + (1 - s) B)^-1 d (A, B: the random
places' and the patches' covariances, d: the means' difference), s by a grid; judged on patches the fit has not seen (4 folds). Terms are dropped, and
widths, as long as the recall stays within TOL.
usage: tools/fit/blurfit.py TABLE.csv [--profile IN --out OUT] [--widths N] [--terms N] [--tol .02]"""
import argparse, numpy as np, os
NAME = dict(t='temperature', h='humidity', c='continentalness', e='erosion', w='weirdness'); OCT = ['t-10', 't-8', 'h-8', 'h-7', 'c-9', 'c-8', 'c-7', 'e-9', 'e-8', 'w-7']
def read(p):
    L = [l.split(',') for l in open(p).read().split('\n') if l]; h = L[0]; A = np.array([[float(x) for x in r] for r in L[1:] if len(r) == len(h)]); return h, A
def weights(P, R, s):
    d = P.mean(0) - R.mean(0); S = s * np.cov(R.T).reshape(len(d), -1) + (1 - s) * np.cov(P.T).reshape(len(d), -1); return np.linalg.solve(S + 1e-9 * np.eye(len(d)) + 0.02 * np.diag(np.diag(S)), d)
def recall(w, P, R, z=3.4):
    r = R @ w; x = (P @ w - r.mean()) / r.std() - z; return np.mean(1 / (1 + np.exp(-x / .15)))
def judge(P, R, folds=4):
    best = (-1, 0)
    for s in (.1, .25, .4, .55, .7, .85, 1.):
        v = np.mean([recall(weights(P[np.arange(len(P)) % folds != f], R, s), P[np.arange(len(P)) % folds == f], R) for f in range(folds)]); best = max(best, (v, s))
    return best
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('table'); ap.add_argument('--profile'); ap.add_argument('--out'); ap.add_argument('--widths', type=int, default=2); ap.add_argument('--terms', type=int, default=6); ap.add_argument('--tol', type=float, default=.02); a = ap.parse_args()
    h, A = read(a.table); W = sorted({int(c.split('@')[1]) for c in h if '@' in c}); P, R = A[A[:, 0] == 1], A[A[:, 0] == 0]
    col = {c: i for i, c in enumerate(h)}; X = lambda D, T: D[:, [col[f'{o}@{w}'] for o, w in T]]
    J = lambda T: judge(X(P, T), X(R, T))[0]
    one = {w: J([(o, w) for o in OCT]) for w in W}; full = [(o, w) for w in W[1:] for o in OCT]
    line = f'{len(P)} patches; recall, one width: ' + ' '.join(f'{w}:{v:.2f}' for w, v in one.items()) + f'; all: {J(full):.2f}'
    # the best pair of widths, then terms dropped one at a time
    import itertools
    sets = [(J([(o, w) for w in c for o in OCT]), c) for n in range(1, a.widths + 1) for c in itertools.combinations(W[1:], n)]; top = max(s[0] for s in sets); _, C = min((len(c), -v, c) for v, c in sets if v >= top - a.tol)[1:]
    T = [(o, w) for w in C for o in OCT]; v = J(T); start = v
    while len(T) > 1:
        u, i = max((J(T[:i] + T[i + 1:]), i) for i in range(len(T)))
        if u < start - a.tol and len(T) <= a.terms: break
        T.pop(i); v = u
    s = judge(X(P, T), X(R, T))[1]; w = weights(X(P, T), X(R, T), s); w = 10 * w / np.abs(w).max()
    print(os.path.basename(a.table)[3:-4].ljust(26), line, f'; picked {v:.2f} (s {s}):', ' '.join(f'{o}@{b}:{k:.2f}' for (o, b), k in zip(T, w)))
    if a.profile:
        L = [l for l in open(a.profile).read().splitlines() if l.split()[:1] not in (['coarse'], ['ideal'])]; i = next(j for j, l in enumerate(L) if l.startswith('table')); L[i] += '' if ' exact' in L[i] else ' exact'   # (the blurs in closed form)
        C = [f'coarse {NAME[o[0]]} {o[1:]} {k:.3f} blur={b}' for (o, b), k in sorted(zip(T, w), key=lambda t: t[0][1])]
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); open(a.out, 'w').write('\n'.join(L[:i] + C + L[i:]) + '\n')
