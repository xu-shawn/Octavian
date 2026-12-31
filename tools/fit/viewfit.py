#!/usr/bin/env python3
"""The whole-world scan's views (profile lines `view`, `viewterm`) for a wanted size, from synthetic worlds that hold a patch of it (tools/fit/cardsample.cpp,
their features by tools/fit/synthfeat.cpp). A view is a climate channel, blurred over about the patch: under a large patch its value lies near a centre, over the
world it has the world's own spread. A place's score is the logarithm of how much likelier its values are under a patch than anywhere: a sum over the
views of (v - CENTRE)^2 / (2 WIDTH^2), with 1 / WIDTH^2 = 1 / (spread under patches)^2 - 1 / (the world's)^2. Each channel gets the blur that tells most.
From features made with slopes=1 also how flat the climate is there: a large patch lies where the channels it is narrow in have next to no slope.
second: a channel's other blur, less what the first tells of it, is a view of its own when it adds this many nats.
usage: viewfit.py RADIUS BLUR1,BLUR2,.. FEATURES.csv[:WEIGHT] ... [least=0.25] [slopes=3] [curves=3] [second=0.25] [blurs=1,2,3 (only these of the list, from 0)] [steep=2,3 (slopes, curvatures and second blurs only by these)] [side=1 (the biome's leaves lie on one side of weirdness 0 only: no `abs`, which would send half of the looks where the biome cannot be)] [felt=1.2 (octaves with a blur past so many of their cells are left out; the card's tables go to 2.7)] [cell=256 (quarts, the scan's widest table cell)] [fa=0.0025,0.01,0.04] > the lines   (blurs in patch radii, as given to synthfeat)
On stderr: the share of the patches kept (each run judged by the fit of the others) among a world's best 1e3 .. 1e7 places, and by stack A's best share fa of cells"""
import sys
import numpy as np
CH = ['temperature', 'humidity', 'continentalness', 'erosion', 'shift', 'weirdness']
def read(path):
    P, F = {}, {}
    for line in open(path):
        t = line.rstrip().split(',')
        if t[0] == 'P': P[int(t[1])] = [float(x) for x in t[2:]]
        elif t[0] == 'O': F.setdefault(int(t[1]), {})[(int(t[2]), int(t[3]), int(t[4]))] = [float(x) for x in t[5:]]
    return P, F
class Data:   # X the patches' values less the world's mean, V the worlds' covariances, both summed over the two stacks; XS, VS by stack
    def __init__(s, files, nb):
        s.nb = nb; XS, VS, W, G, PH = [], [], [], [], []; iu = np.triu_indices(nb); s.oct = None
        for g, f in enumerate(files):
            path, _, w = f.partition(':'); P, F = read(path)
            for i in F:
                if s.oct is None: s.oct = sorted({k[:2] for k in F[i]})
                n = len(s.oct) * nb; x = np.zeros((2, n)); v = np.zeros((2, n, n)); ph = np.zeros((2, len(s.oct)))
                for k, (c, o) in enumerate(s.oct):
                    for side in (0, 1):
                        r = F[i][(c, o, side)]; q = slice(k * nb, (k + 1) * nb); ph[side, k] = r[0]; x[side, q] = np.subtract(r[1:1 + nb], r[1 + nb:1 + 2 * nb])
                        t = np.zeros((nb, nb)); t[iu] = r[1 + 2 * nb:]; v[side, q, q] = t + t.T - np.diag(np.diag(t))
                XS.append(x); VS.append(v); W.append(float(w or 1) / len(F)); G.append(g); PH.append(ph)
        s.XS = np.array(XS); s.VS = np.array(VS); s.X = s.XS.sum(1); s.V = s.VS.sum(1); s.W = np.array(W) / sum(W); s.G = np.array(G); s.PH = np.array(PH)
def slopes(files, oct, nb, letter='S', order=1):   # the S (C: curvatures, order 2) lines of synthfeat slopes=1: [world, stack, octave, blur, along], and their variance over the world; in climate a 1000 quarts
    G, H = [], []
    for f in files:
        F, R = {}, {}
        for l in open(f.partition(':')[0]):
            t = l.rstrip().split(',')
            if t[0] == 'P': R[int(t[1])] = (1000 / float(t[4])) ** order
            elif t[0] == letter: F.setdefault(int(t[1]), {})[(int(t[2]), int(t[3]), int(t[4]))] = np.array([float(x) for x in t[5:]]).reshape(nb, 3)
        if not F: return None, None
        for i in F: G.append([[F[i][(c, j, s)][:, :2] * R[i] for c, j in oct] for s in (0, 1)]); H.append([[F[i][(c, j, s)][:, 2] * R[i] ** 2 for c, j in oct] for s in (0, 1)])
    return np.array(G), np.array(H)
def main():
    opt = dict(a.split('=') for a in sys.argv[1:] if '=' in a); arg = [a for a in sys.argv[1:] if '=' not in a]; rad = float(arg[0]); B = [float(x) for x in arg[1].split(',')]; nb = len(B)
    allowed = [int(x) for x in opt['blurs'].split(',')] if 'blurs' in opt else list(range(nb))   # (which of the features' blurs may be used)
    steep = [int(x) for x in opt['steep'].split(',')] if 'steep' in opt else allowed   # (and of those, by slopes, curvatures and second blurs)
    least = float(opt.get('least', .25)); FA = [float(x) for x in opt.get('fa', '0.0025,0.01,0.04').split(',')]; D = Data(arg[2:], nb); n = len(D.X); log = lambda *a: print(*a, file=sys.stderr)
    cs = sorted({c for c, _ in D.oct}); nc = len(cs); X = np.zeros((2, n, nc, nb)); V = np.zeros_like(X); R = np.random.default_rng(1)
    cell = float(opt.get('cell', 256)); far = float(opt.get('felt', 1.2)); felt = lambda j, b: b in allowed and B[b] * rad * 2. ** j < far and 2. ** j * cell <= 4   # (an octave whose lattice is finer than the blur is gone: its features are only the noise of their making; and the card's tables take lattices of a quarter of their cell or wider)
    for k, (c, j) in enumerate(D.oct):
        for b in range(nb):
            if not felt(j, b): continue
            i = k * nb + b; X[:, :, cs.index(c), b] += D.XS[:, :, i].T; V[:, :, cs.index(c), b] += D.VS[:, :, i, i].T
    kinds = [q for q in (slopes(arg[2:], D.oct, nb), slopes(arg[2:], D.oct, nb, 'C', 2)) if q[0] is not None]; most = [int(opt.get('slopes', 3)), int(opt.get('curves', 3))]; Y = np.zeros((2, 2, n, nc, nb, 2)); H = np.zeros((2, 2, n, nc, nb))   # (first axis: slopes, curvatures)
    for w, (g, h) in enumerate(kinds):
        for k, (c, j) in enumerate(D.oct):
            for b in range(nb):
                if felt(j, b): Y[w][:, :, cs.index(c), b] += g[:, :, k, b].transpose(1, 0, 2); H[w][:, :, cs.index(c), b] += h[:, :, k, b].T
    S = X.sum(0); T = V.sum(0); U = Y.sum(1); HT = H.sum(1)
    # "blurs" past nb: nb + p * nb + q, blur p less the part of it that blur q tells (by the world's own covariance): new information at the same place
    gain = np.zeros((nc, nb, nb)); X, V = (np.concatenate([a, np.zeros((2, n, nc, nb * nb))], 3) for a in (X, V)); on = np.array([[felt(j, b) for b in range(nb)] for _, j in D.oct])
    for c in range(nc):
        C = np.zeros((2, n, nb, nb))
        for k, (ch, j) in enumerate(D.oct):
            if ch == cs[c]: C += (D.VS[:, :, k * nb:k * nb + nb, k * nb:k * nb + nb] * np.outer(on[k], on[k])).transpose(1, 0, 2, 3)
        A = np.einsum('i,sipq->pq', D.W, C)
        for p in range(nb):
            for q in range(nb):
                if p == q or A[q, q] < 1e-9: continue
                g = gain[c, p, q] = A[p, q] / A[q, q]; b = nb + p * nb + q; v = C[:, :, p, p] - 2 * g * C[:, :, p, q] + g * g * C[:, :, q, q]
                if D.W @ v.sum(0) > .02 * A[p, p]: X[:, :, c, b] = X[:, :, c, p] - g * X[:, :, c, q]; V[:, :, c, b] = v
    S = X.sum(0); T = V.sum(0); second = float(opt.get('second', .25))
    side = int(opt.get('side', 0)); certain = len(np.unique(D.G)) >= 5; one_sided = lambda x, W: abs(W @ x) > 2 * np.sqrt(W @ (x - W @ x) ** 2)
    def fit(W):
        W = W / W.sum(); out = []; neff = 1 / (W ** 2).sum()
        def told(c, bs):   # the best of these blurs of channel c
            best = None
            for b in bs:
                x, v = S[:, c, b], W @ T[:, c, b]
                if v < 1e-9: continue
                for ab in (0, 1):
                    y = np.abs(x) if ab else x; m = W @ y; s2 = (W @ (y - m) ** 2) * (neff + 1) / max(neff - 1, 1) + 2e-3 * v
                    two = CH[cs[c]] == 'weirdness' and one_sided(x, W) and not certain and not side
                    if ab and side and CH[cs[c]] == 'weirdness': continue
                    if two and not ab: continue   # (few runs: each is one family, on one side; the rule may be as good on the other)
                    if ab and m < 1.2 * np.sqrt(s2): continue   # (a hump round 0: a plain view says the same)
                    kl = .5 * (s2 / v - 1 - np.log(s2 / v) + (W @ y ** 2 - s2) / v) - 0 if not ab else -.5 * np.log(s2 / v) - .5 + .5 * (W @ y ** 2) / v - np.log(2)
                    if best is None or kl > best[0]: best = (kl, c, b, ab, m, s2, v)
            return best
        for c in range(nc):
            best = told(c, range(nb))
            if best: out.append(best)
        out = sorted([o for o in out if o[0] >= least and o[5] < .9 * o[6]], key=lambda o: -o[0])[:5]; sl = []
        for o in out[:]:   # what a second blur of the same channel adds
            best = told(o[1], [nb + p * nb + o[2] for p in range(nb) if p in steep])
            if best and best[0] >= second and best[5] < .9 * best[6]: sl.append(best)
        for w in range(len(kinds)):   # the slopes: along x and z alike, around 0; what they tell comes on top of the values (at one place a smooth field's value and slope are independent, and so are the slope and the curvature's parts that are not in the value)
            of = []
            for c in range(nc):
                best = None
                for b in range(nb):
                    h = W @ HT[w, :, c, b]
                    if h < 1e-9 or b not in steep: continue
                    s2 = (W @ (U[w, :, c, b] ** 2).sum(1)) / 2 * (neff + 1) / max(neff - 1, 1) + 2e-3 * h; kl = s2 / h - 1 - np.log(s2 / h)
                    if s2 < .8 * h and (best is None or kl > best[0]): best = (kl, c, b, 2 + w, 0., s2, h)
                if best and best[0] >= least * (1 + w): of.append(best)
            sl += sorted(of, key=lambda o: -o[0])[:most[w]]
        room = 10 - len(out)
        for o in sorted(sl, key=lambda o: -o[0] / (2 if o[3] >= 2 else 1)):   # (a slope is two channels)
            if (2 if o[3] >= 2 else 1) <= room: out.append(o); room -= 2 if o[3] >= 2 else 1
        return out
    def llr(views, x, u):   # x[n, c, b], u[kind, n, c, b, 2] the slopes
        L = np.zeros(x.shape[0])
        for kl, c, b, ab, m, s2, v in views:
            if ab >= 2: g = (u[ab - 2, :, c, b] ** 2).sum(1); L += -.5 * g / s2 + .5 * g / v - np.log(s2 / v); continue
            y = x[:, c, b]; z = np.abs(y) if ab else y; L += -.5 * (z - m) ** 2 / s2 + .5 * y * y / v - .5 * np.log(s2 / v) - (np.log(2) if ab else 0)
        return L
    gs = np.unique(D.G); folds = [(D.G != g, D.G == g) for g in gs] if len(gs) > 1 else [(np.arange(n) % 5 != g, np.arange(n) % 5 == g) for g in range(5)]
    L = np.zeros(n); keepA = np.zeros((n, len(FA)))
    for tr, te in folds:
        vw = fit(D.W * tr); L[te] = llr(vw, S[te], U[:, te])
        for i in np.where(te)[0]:   # the rank of the patch's own A cell among A's cells, by how likely B completes them
            z = R.standard_normal((40000, len(vw))); cost = np.zeros(len(z)); mine = 0.
            for q, (kl, c, b, ab, m, s2, v) in enumerate(vw):
                w2 = 1 / (1 / s2 - 1 / v); ce = m * w2 / s2
                if ab >= 2: e = R.standard_normal((len(z), 2)) * np.sqrt(H[ab - 2, 0, i, c, b]); f = .5 / (H[ab - 2, 1, i, c, b] + w2); cost += f * (e ** 2).sum(1); mine += f * (Y[ab - 2, 0, i, c, b] ** 2).sum(); continue
                g = lambda a: np.minimum((np.abs(a) if ab else a) - ce, 1e9 if not ab else 1e9) ** 2 / (2 * (V[1, i, c, b] + w2)); cost += g(z[:, q] * np.sqrt(V[0, i, c, b])); mine += g(X[0, i, c, b])
            keepA[i] = mine <= np.quantile(cost, FA)
    v0 = fit(D.W); N = (2 * 7499996 / (rad + 20)) ** 2 / (2 * np.pi); o = np.argsort(-L); cum = np.cumsum(D.W[o] * np.exp(-L[o])) * N; r = []
    for K in (1e3, 1e4, 1e5, 1e6, 1e7): i = np.searchsorted(cum, K); r.append(D.W[L >= (L[o][i - 1] if i else 1e9)].sum())
    log(f'{n} worlds of {len(gs)} runs, effective {1 / (D.W ** 2).sum():.0f}; ln likelihood ratio 10/50/90%:', np.round(np.quantile(L, [.1, .5, .9]), 1), ' kept among the best 1e3..1e7 places:', np.round(r, 2), ' by A\'s best', FA, ':', np.round(D.W @ keepA, 2))
    top = max(1e-9, v0[0][0])
    for kl, c, b, ab, m, s2, v in v0:
        w2 = 1 / (1 / s2 - 1 / v); print(f'view {m * w2 / s2:.5f} {np.sqrt(w2):.5f}' + ('', ' abs', ' slope', ' curve')[ab] + f'   # {CH[cs[c]]}: {m:.3f} +- {np.sqrt(s2):.3f} under patches, +- {np.sqrt(v):.3f} over the world; {kl:.2f} nats')
        for bb, coef in [(b, 1)] if b < nb else [((b - nb) // nb, 1), ((b - nb) % nb, -gain[c, (b - nb) // nb, (b - nb) % nb])]:
            for k, (ch, j) in enumerate(D.oct):
                if ch == cs[c] and felt(j, bb) and D.W @ (kinds[ab - 2][1][:, :, k, bb].sum(1) if ab >= 2 else D.V[:, k * nb + bb, k * nb + bb]) > 2e-3 * v: print(f'viewterm {CH[ch]} {j} {coef:.5g} blur={B[bb] * rad:.0f}')
main()
