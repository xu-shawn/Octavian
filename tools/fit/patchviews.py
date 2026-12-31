#!/usr/bin/env python3
"""The whole-world scan's views (profile lines `view`, `viewterm`) from real patches: patchviews.py PROFILE FEATURES [least=0.15] [slopes=2] [seconds=2] [signed=1: a weirdness view of one sign only] > the profile with new views.
FEATURES by tools/fit/patchfeat.cpp: every wide octave, blurred by several widths, at the centroid of each known patch and at random places of the same worlds. Where tools/fit/viewfit.py looks at the
climate at one cell of a sampler patch, this looks at the patch's middle, and a place of the scan need not lie in the patch: a look around it finds the way. Each channel gets the blur that tells
most (nats: the expected ln likelihood ratio of patch against world, both normal), over all its octaves the card's tables take; then slopes, then a second blur less what the first tells of it.
New views need a new cut: tools/fit/leancut.sh. On stderr: each view's nats."""
import sys, re
import numpy as np
NAME = dict(t='temperature', h='humidity', c='continentalness', e='erosion', w='weirdness')
def main():
    arg = [a for a in sys.argv[1:] if '=' not in a]; opt = dict(a.split('=') for a in sys.argv[1:] if '=' in a); base = open(arg[0]).read().rstrip().split('\n')
    b = open(arg[1], 'rb').read(); i = b.index(b'\n'); head = b[:i].decode().split(); D = np.frombuffer(b[i + 1:], np.float16).reshape(-1, len(head)).astype(float)
    P, Q = D[D[:, 0] == 1], D[D[:, 0] == 0]; col = {}
    for k, n in enumerate(head[4:], 4): c, o, w, s = re.fullmatch(r'(\w)(-\d+)@([\d.e+]+)([vxz])', n).groups(); col[c, int(o), float(w), s] = k
    blurs = sorted({k[2] for k in col}); least = float(opt.get('least', .15)); cell = max(int(v) for l in base if l.startswith('table ') for v in l.split()[1:3])   # quarts, the scan's widest table cell
    # an octave the blur is too wide for (2.5 of its lattice cells: six corners each way) takes part with its own widest blur; none on a lattice finer than a quarter of the table's cell
    def terms(c, w): t = [(c, o, max([v for v in blurs if v <= min(w, 2.5 * 2. ** -o)], default=0), 1.) for o in sorted({k[1] for k in col if k[0] == c}) if 2. ** -o * 4 >= cell]; return [x for x in t if x[2]]
    val = lambda M, t, s='v': sum(k * M[:, col[c, o, w, s]] for c, o, w, k in t); width = lambda s2, v2: (1 / (1 / s2 - 1 / v2)) ** .5
    def value(t):   # nats, centre, width, abs, what it is
        p, q = val(P, t), val(Q, t); v2 = (q * q).mean(); ab = t[0][0] == 'w' and not int(opt.get('signed', 0)) and min((p > 0).mean(), (p < 0).mean()) > .05; y = np.abs(p) if ab else p; m, s2 = y.mean(), y.var() * (1 + 2 / len(p))
        if t[0][0] == 'w' and int(opt.get('signed', 0)): s2 = min(s2, .8 * v2)   # (as wide as the world, but to one side: a view needs a width)
        if s2 >= .95 * v2: return None
        n = .5 * (s2 / v2 - 1 - np.log(s2 / v2) + m * m / v2) if not ab else -.5 * np.log(s2 / v2) - .5 + .5 * (y * y).mean() / v2 - np.log(2)
        w = width(s2, v2); return n, m * w * w / s2, w, ab, f'{m:.3f} +- {s2 ** .5:.3f} over patches, +- {v2 ** .5:.3f} over the world'
    def slope(t):
        t = [(c, o, w, 1000 * k / w) for c, o, w, k in t]; s2, v2 = ((np.concatenate([val(M, t, 'x'), val(M, t, 'z')]) ** 2).mean() for M in (P, Q)); r = s2 / v2
        return (r - 1 - np.log(r), 0., width(s2, v2), False, f'+- {s2 ** .5:.3f} over patches, +- {v2 ** .5:.3f} over the world') if r < .95 else None
    first, steep, more = [], [], []
    for c in NAME:
        T = {tuple(terms(c, w)): w for w in blurs}; T = {t: w for t, w in T.items() if t}; a = [(value(t), list(t), '') for t in T]; a = [x for x in a if x[0]]
        s = [(slope(t), list(t), 'slope') for t in T]; s = [x for x in s if x[0]]; key = lambda x: x[0][0]
        if s: steep.append(max(s, key=key))
        if not a: continue
        f = max(a, key=key); first.append(f); g = []
        for t in T:   # another blur, less its regression on the first
            if list(t) == f[1] or f[0][3]: continue
            u, v = val(Q, t), val(Q, f[1]); r = (u * v).mean() / (v * v).mean(); t2 = list(t) + [(c, o, w, -r * k) for c, o, w, k in f[1]]; x = value(t2)
            if x and (val(Q, t2) ** 2).mean() > .02 * (u * u).mean(): g.append((x, t2, ''))
        if g: more.append(max(g, key=key))
    pick = lambda L, n, l: sorted([x for x in L if x[0][0] >= l], key=lambda x: -x[0][0])[:n]
    V, out = pick(first, 5, least), []; many = lambda V: sum(2 if k else 1 for _, _, k in V); octs = lambda V: len({x[:2] for _, t, _ in V for x in t})
    for x in pick(steep, int(opt.get('slopes', 2)), 2 * least) + pick(more, int(opt.get('seconds', 2)), 1.5 * least):   # (the card's lean scan: ten channels, a slope is two of them, and twelve octaves; past that the engine would go on without the card)
        if many(V + [x]) <= 10 and octs(V + [x]) <= 12: V.append(x)
    for (n, m, w, ab, say), t, kind in V:
        out.append(f'view {m:.5f} {w:.5f}' + (' abs' if ab else '') + (' ' + kind if kind else '') + f'   # {NAME[t[0][0]]}: {say}; {n:.2f} nats'); out += [f'viewterm {NAME[c]} {o} {k:.6g} blur={w:g}' for c, o, w, k in t]
    i = next(k for k, l in enumerate(base) if l.startswith('view ')); j = max(k for k, l in enumerate(base) if l.startswith('viewterm')) + 1
    print('\n'.join(base[:i] + out + base[j:])); print(f'{len(P)} patches; ' + ', '.join(f'{t[0][0]}{"|" if v[3] else ""}{k[:2]}@{max(x[2] for x in t):g}{"-" if any(x[3] != 1 for x in t) else ""} {v[0]:.2f}' for v, t, k in V) + f'; {sum(v[0] for v, _, _ in V):.1f} nats', file=sys.stderr)
main()
