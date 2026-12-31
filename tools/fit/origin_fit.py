#!/usr/bin/env python3
"""tools/fit/origin_fit.py: the gate windows, the phase cost, the disc lines and the ladder of a (0, 0) profile, fitted to worlds that hold a patch of a very large size.

usage: origin_fit.py BIOME NULL.feat OUT.prof OLD.prof SAMPLE.feat[.gz][:SAMPLE.csv[:SAMPLE.log]]... radius=R x=X [discs=5] [seed=1] [quiet=1] [smooth=0|1] [lose=.015] [tend=NS] [dscale=1] [minhalf=0] [temper=.5] [check=1] [joint=MOVES] [tphase=NS] [byrun=1]
  tend: ns a seed past the discs costs (the origin's rule and the floods); dscale: the phase and disc stages cost that many times the constants below (both from a real run: tools/fit/origin_prices.sh); tphase: the phase stage's own price instead
  joint: that many moves of all windows, limits, rooms, weights and centres together after the climb (600-1500; old growth pine taiga: +4% on held-out runs); byrun=0: every root of the table is an ancestor of its own
  groups=6,6,6 xs=1.37,1.5,1.49: a front for several targets (origin's front=1): so many of the files belong to each, every target weighs the same, each has its own X; only=cew: the channels it may use (the others are left to the targets' own stages; tend is then what these cost a seed, all targets together)
  gate=24,40,35: the gate's price, ps an index: the first, then by the first window's share and its square (a family of N targets shares one: 13.3,0,0 for 4)
  SAMPLE.feat: tools/fit/originfeat.cpp of synthetic worlds with a patch of X M blocks^2 or more at the origin, SAMPLE.csv: tools/fit/cardsample.cpp's table of the same worlds (their
  ancestors, exact sizes and what each lattice step makes of them); NULL.feat: the same RADIUS, 'random N'. OLD.prof: its head is taken over.

The score is a sum of costs: WEIGHT s(2 d) for an octave's y-phases (the RNG alone), and (v - CENTRE)^2 / (2 WIDTH^2) for a channel's mean v over points around the
origin, of its longest octaves. Weights come from a logistic regression of the wanted worlds against the random ones that are hardest to tell from them, the stages'
order from cost over share turned down, and the windows and limits from a search for the most wanted worlds found per second of a card, on the costs below.
Random worlds are put together stack by stack from the random seeds' rows: the stacks are independent, so 1.5 million of them come from 100,000 rows.
SAMPLE.log: the run's own ln P. A run stands for the chance it found: runs are weighed by exp(temper ln P) (temper=.5: the estimates are noisy themselves).
Worlds of one ancestor (or one run) are related: the fit is repeated on half the ancestors and tried on the other half."""
import gzip, os, re, sys
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
from scipy.optimize import minimize
NAME = {'t': 'temperature', 'h': 'humidity', 'c': 'continentalness', 'e': 'erosion', 'w': 'weirdness'}
RINGS = [(0,), (2,), (3,), (4,), (0, 2), (2, 4), (1, 3), (1, 2, 3), (2, 3, 4), (2, 5), (0, 0, 0, 0, 3), (0, 0, 0, 0, 3, 5), 'q']   # (the last but one: found for flower forest)  # of 0 .25 .5 .75 1 1.5 RADIUS, 8 points each (the origin: 1); q: the .75 circle, with the spread over its points
pts = lambda r: 8 if r == 'q' else 1 if r[0] == 'g' else sum(8 if i else 1 for i in r)
FRAC = [0, .25, .5, .75, 1., 1.5]
WIDE = [.4, .6, .9, 1.3, 1.8]; GAUSS = ['g0', 'g1', 'g2', 'g3', 'g4']   # one mean weighed by a Gaussian of .4 .. 1.8 RADIUS (R:g), its octaves blurred as a whole: exact however many cells it spans
T_CORNER = .018   # ns a lattice corner of such a mean, one octave and stack
corners = lambda i, radius, o: (2 * max(1, int(np.ceil(1.8 * np.sqrt((WIDE[i] * radius * 2. ** o) ** 2 + .119))))) ** 2
def t_disc(octs, r):   # ns a stack of a disc line
    return sum(T_OCT(0) + DSCALE * T_CORNER * corners(int(r[1]), RADIUS, o) for o in octs) if r[0] == 'g' else len(octs) * T_OCT(pts(r))
# GTX 1080 Ti: ps an index, ns a gated seed, ns a seed that is left, by runs of six fitted profiles cut short after each stage (tools/fit/origin_prices.sh). The gate is most of a card's work at (0, 0): 30-38 ps of 40-70. (The
# log's own shares of the card are no guide to these: they split the time between kernels in flight at once, and gates fitted to them come out too narrow.)
GATE0, GATE1, GATE2 = 24., 40., 35.
T_PHASE = lambda n: .15
T_OCT = lambda pts: 1. + .04 * pts
T_END = 250.   # everything behind the discs, a seed that gets there: 140-210 with a count before the floods, 400-670 without
smooth = lambda d: (2 * d) ** 2 * (3 - 4 * d)
fold = lambda p, c: np.abs((p - c + .5) % 1 - .5)

ONLY = 'thcew'
class Rows:
    def __init__(self, path):
        with (gzip.open if path.endswith('.gz') else open)(path, 'rb') as f:
            head = f.readline().decode().strip().split(','); a = np.frombuffer(f.read(), np.float16 if '.f16' in path else np.float32).astype(np.float32)   # (.f16: the same in half precision)
        self.a = a.reshape(-1, len(head)); self.i = {k: j for j, k in enumerate(head)}; self.n = len(self.a)
        self.oct = {}
        for k in head:
            if k.endswith('_p0') and k[0] in ONLY: self.oct.setdefault(k[0], []).append(int(k[1:-3]))
    def p(self, c, o, k): return self.a[:, self.i[f'{c}{o}_p{k}']]
    def v(self, c, octs, k, rings):   # the mean over the points of the octaves' sum, one stack
        if rings == 'q': rings = (3,)
        if rings[0] == 'g': return sum(self.a[:, self.i[f'{c}{o}_m{k}{6 + int(rings[1])}']] for o in octs)
        n = sum(8 if r else 1 for r in rings); s = 0
        for o in octs:
            for r in rings: s = s + self.a[:, self.i[f'{c}{o}_m{k}{r}']] * ((8 if r else 1) / n)
        return s

class World:   # random worlds put together from rows, or the sample itself
    def __init__(self, rows, pick=None): self.r, self.pick, self.n = rows, pick, rows.n if pick is None else len(next(iter(pick.values())))
    def take(self, x, c, k): return x if self.pick is None else x[self.pick[c, k]]
    def fold(self, c, o, ce, k): return self.take(fold(self.r.p(c, o, k), ce), c, k)
    def phase(self, terms):   # both stacks' cost of the octaves
        s = np.zeros(self.n, np.float32)
        for c in sorted({t[0] for t in terms}):
            for k in (0, 1): s += self.take(sum(np.float32(w) * smooth(fold(self.r.p(cc, o, k), ce)) for cc, o, ce, w in terms if cc == c), c, k)
        return s
    def disc(self, c, octs, rings): return [self.take(self.r.v(c, octs, k, rings), c, k) for k in (0, 1)]
    def spread(self, c, octs):   # the variance of both stacks' sum over the 8 points of the .75 circle
        a = [sum(self.r.a[:, self.r.i[f'{c}{o}_q{k}0']:self.r.i[f'{c}{o}_q{k}0'] + 8] for o in octs) for k in (0, 1)]; out = np.empty(self.n, np.float32)
        for i in range(0, self.n, 200000): j = slice(i, i + 200000); out[j] = sum(a[k][j] if self.pick is None else a[k][self.pick[c, k][j]] for k in (0, 1)).var(1)
        return out
    def keep(self, m): return World(self.r, {q: i[m] for q, i in self.pick.items()})

def compose(rows, windows, n, g):   # n random worlds within the windows (channel, octave, centre, half); their share of all
    pick, share = {}, 1.
    for c in rows.oct:
        for k in (0, 1):
            m = np.ones(rows.n, bool)
            for cc, o, ce, h in windows:
                if cc == c: m &= fold(rows.p(c, o, k), ce) <= h
            i = np.flatnonzero(m); share *= len(i) / rows.n; pick[c, k] = i[g.integers(0, len(i), n)]
    return World(rows, pick), share

def smoothed(rows, S, n, g):
    """n worlds like the sample's. Per channel, pairs of random stacks tilted (exponentially, then by a ratio of normal densities) until the ring means of its long octaves,
    at 0, .5 and 1 RADIUS, are spread as the sample's: a large patch asks for values around the origin, and most of the y-phases follow. Where the sample's phases say more in
    run after run (a flat field, no swings within the patch), the tilt takes them in, as far as the runs agree: the worlds of one run are related."""
    pick = {}; R_ = int(S.run.max()) + 1
    for c in rows.oct:
        os_ = rows.oct[c]; parts_ = [(o,) for o in os_[:2]] + ([tuple(os_[2:])] if len(os_) > 2 else []); nr = 3 * len(parts_); ph = os_[:4]
        f = lambda R, k: np.stack([R.v(c, q, k, (r,)) for q in parts_ for r in (0, 2, 4)] + [smooth(fold(R.p(c, o, k), 0.)) for o in ph], 1).astype(np.float64)
        t = [f(rows, k) for k in (0, 1)]; x = f(S, 0) + f(S, 1); sc = t[0].std(0) + 1e-9
        x0 = x[:, 0:nr:3].sum(1); parts = [np.ones(len(x), bool)]
        if c == 'w' and .08 < (x0 > 0).mean() < .92: parts = [x0 > 0, x0 <= 0]
        want = None
        for turn in (0, 1):   # the ring means alone; then the phases as far as they are more than those imply
            got = [[], []]; d = nr if turn == 0 else x.shape[1]
            for m in parts:
                y = x[m]; mu = y.mean(0); k_ = len(y) / len(x); cov = np.cov(y[:, :nr].T) * 1.1 + np.diag((.1 * sc[:nr]) ** 2)
                if turn: mu[nr:] = want
                def dual(l):
                    a = [q[:, :d] @ (l / sc[:d]) for q in t]; top = [q.max() for q in a]; e = [np.exp(q - u) for q, u in zip(a, top)]
                    return sum(np.log(q.mean()) + u for q, u in zip(e, top)) - l @ (mu[:d] / sc[:d]) + 1e-3 * (l @ l), sum((q[:, None] * h[:, :d]).sum(0) / q.sum() for q, h in zip(e, t)) / sc[:d] - mu[:d] / sc[:d] + 2e-3 * l
                l = minimize(dual, np.zeros(d), jac=True, method='L-BFGS-B').x / sc[:d]; M = 12 * n; i = []
                for q in t: e = q[:, :d] @ l; e = np.exp(e - e.max()); i.append(g.choice(len(q), M, p=e / e.sum()))
                T = (t[0][i[0]] + t[1][i[1]])[:, :nr]; m0, c0 = T.mean(0), np.cov(T.T) + np.diag((.02 * sc[:nr]) ** 2); q2 = lambda u, C: np.einsum('ij,jk,ik->i', u, np.linalg.inv(C), u)
                w = np.exp(np.clip(.5 * q2(T - m0, c0) - .5 * q2(T - mu[:nr], cov), -50, 4)); w = np.minimum(w, np.quantile(w, .999)); j = g.choice(M, int(round(n * k_)) + 1, p=w / w.sum())
                for k in (0, 1): got[k].append(i[k][j])
            o = g.permutation(sum(len(q) for q in got[0]))[:n]
            for k in (0, 1): pick[c, k] = np.concatenate(got[k])[o]
            if not turn:
                imp = (t[0][pick[c, 0]] + t[1][pick[c, 1]])[:, nr:].mean(0); by = np.stack([x[S.run == r][:, nr:].mean(0) for r in range(R_)]); dev = by.mean(0) - imp
                s2 = np.maximum(by.var(0, ddof=1) if R_ > 1 else 0, (.25 * (1 - (by.mean(0) - 1) ** 2)) ** 2) / R_; want = imp + dev * np.maximum(0, 1 - s2 / (dev ** 2 + 1e-12))
    return World(rows, pick)

def logistic(X0, X1, ridge):   # non-negative weights; X0 random, X1 wanted; both classes weigh the same
    sd = np.concatenate([X0[:: max(1, len(X0) // 20000)], X1]).std(0) + 1e-6; A, B = X0 / sd, X1 / sd; w0, w1 = 1 / len(A), 1 / len(B)
    def f(t):
        a, b = A @ t[1:] + t[0], B @ t[1:] + t[0]   # the cost: high for a random world
        l = w0 * np.logaddexp(0, -a).sum() + w1 * np.logaddexp(0, b).sum() + ridge * (t[1:] ** 2).sum()
        ga, gb = -w0 / (1 + np.exp(np.minimum(a, 50))), w1 / (1 + np.exp(np.minimum(-b, 50)))
        return l, np.concatenate([[ga.sum() + gb.sum()], A.T @ ga + B.T @ gb + 2 * ridge * t[1:]])
    r = minimize(f, np.zeros(X0.shape[1] + 1), jac=True, bounds=[(None, None)] + [(0, None)] * X0.shape[1], method='L-BFGS-B'); return r.x[1:] / sd

class Fit: pass
def fit(rows, S, G, ndisc, seed, say):
    g = np.random.default_rng(seed); X = smoothed(rows, S, 20000, g) if G else World(S); F = Fit()
    # the octaves' phases: the centre they gather at and how closely
    lay = []
    for c in rows.oct:
        for o in rows.oct[c]:
            p = np.concatenate([X.take(X.r.p(c, o, k), c, k) for k in (0, 1)]); C = np.cos(2 * np.pi * p).mean(); lay.append((c, o, 0. if C > 0 else .5, abs(C)))
    lay = sorted(lay, key=lambda l: -l[3]); win = [l for l in lay if l[3] > .3][:4]; terms = [l[:3] for l in lay if l[3] > .06][:12]
    qh = lambda l, q: float(np.quantile(np.maximum(X.fold(l[0], l[1], l[2], 0), X.fold(l[0], l[1], l[2], 1)), q))
    loose = [(c, o, ce, min(.5, qh((c, o, ce), .99))) for c, o, ce, R in win]
    N, share = compose(rows, loose, 300000, g)
    # weights of the phases alone, against the hardest
    cols = lambda W, ts: np.stack([W.phase([(c, o, ce, 1.)]) for c, o, ce in ts], 1)
    P1, P0 = cols(X, terms), cols(N, terms); w = logistic(P0, P1, 1e-3)
    for _ in range(2): s0, s1 = P0 @ w, P1 @ w; hard = s0 <= np.quantile(s1, .97); w = logistic(P0[hard], P1, 1e-3)
    s0, s1 = P0 @ w, P1 @ w
    # discs, one after another, by cost over share turned down, each at 96% of what is left of the sample
    def cand(c):
        for d in range(1, min(4, len(rows.oct[c])) + 1):
            for r in RINGS:
                if r != 'q' or d <= 3: yield c, tuple(rows.oct[c][:d]), r
            if int(opt.get('gauss', 1)) and f'{c}{rows.oct[c][0]}_m06' in rows.i:
                for q in GAUSS:
                    if WIDE[int(q[1])] * RADIUS * 2. ** rows.oct[c][d - 1] <= 4.4: yield c, tuple(rows.oct[c][:d]), q
    def columns(W, q, ab, m, sd, sv):   # a disc's costs before their weights
        v = sum(W.disc(*q)); e = (((np.abs(v) if ab else v) - m) ** 2 / (2 * sd * sd))[:, None]; return np.concatenate([e, (W.spread(*q[:2]) / (2 * sv * sv))[:, None]], 1) if q[2] == 'q' else e
    chosen, alive0, alive1 = [], s0 <= np.quantile(s1, .95), s1 <= np.quantile(s1, .95); C0, C1 = [P0], [P1]; k1 = np.flatnonzero(alive1)
    for step in range(ndisc):
        best = None; sub = np.flatnonzero(alive0); sub = sub[g.permutation(len(sub))[:30000]]; NN = N.keep(sub)
        if len(sub) < 300: break
        XX = X.keep(np.flatnonzero(alive1)) if X.pick is not None else World(X.r, {(c, k): np.flatnonzero(alive1) for c in rows.oct for k in (0, 1)})
        for c in rows.oct:
            for q in cand(c):
                if q in [x[0] for x in chosen]: continue
                v1 = sum(XX.disc(*q)); ab = c == 'w' and .08 < (v1 > 0).mean() < .92; v1 = abs(v1) if ab else v1; m, sd = float(np.median(v1)), float(v1.std() + 1e-4); sv = float(np.sqrt(XX.spread(*q[:2]).mean()) + 1e-4) if q[2] == 'q' else 1.
                e1, e0 = columns(XX, q, ab, m, sd, sv), columns(NN, q, ab, m, sd, sv); u = logistic(e0[:8000], e1, 1e-3) if e1.shape[1] > 1 else np.ones(1); e1, e0 = e1 @ u, e0 @ u
                ps = max((e0 <= np.quantile(e1, .96)).mean(), 1e-4); t = 2 * t_disc(q[1], q[2]) * .75 + 1.
                sc = t / (1 - ps) if step < 2 else np.log(ps) + .02 * t   # (early the order counts, later what it turns down)
                if best is None or sc < best[0]: best = (sc, q, ab, m, sd, sv, ps)
        sc, q, ab, m, sd, sv, ps = best
        if ps > .85: break
        chosen.append((q, ab, m, sd, sv)); C0.append(columns(N, q, ab, m, sd, sv)); C1.append(columns(X, q, ab, m, sd, sv))
        A0, A1 = np.concatenate(C0, 1), np.concatenate(C1, 1); w = logistic(A0[alive0], A1, 2e-3)
        for _ in range(2):
            s0, s1 = A0 @ w, A1 @ w; hard = s0 <= np.quantile(s1, .98)
            if hard.sum() < 200: break
            w = logistic(A0[hard], A1, 2e-3)
        s0, s1 = A0 @ w, A1 @ w; alive0, alive1 = s0 <= np.quantile(s1, .95), s1 <= np.quantile(s1, .95)
        if say: print(f'  disc {step + 1}: {NAME[q[0]]} {q[1]} {"circle .75, spread" if q[2] == "q" else f"Gaussian {WIDE[int(q[2][1])]}" if q[2][0] == "g" else [FRAC[r] for r in q[2]]}  mean {m:.3f} +- {sd:.3f}{f", spread {sv:.3f}" if q[2] == "q" else ""}, alone passes {ps:.3f} of what is left; so far {alive0.mean():.2e} at 95%')
    w = [float(x) for x in w]; nt = len(terms); F.terms = [(*t, x) for t, x in zip(terms, w[:nt]) if x > .02]; F.discs = []; at = nt
    for q, ab, m, sd, sv in chosen:
        x, y = w[at], w[at + 1] if q[2] == 'q' else 0.; at += 2 if q[2] == 'q' else 1
        if x > .02 or y > .02: F.discs.append((*q, ab, m, sd, max(x, 1e-4), sv, y))
    F.loose = loose; F.windows = {(c, o, ce): h for c, o, ce, h in loose}
    # the search over windows and limits
    n = 1500000; N, share = compose(rows, loose, n, g)
    def stages(W):   # the cost after the phases, then a disc: with its first stack alone (the other may still move the mean by z of its spreads), and with both
        out = [W.phase(F.terms)]; s = out[0]; F.raw = []
        for d, (c, oc, r, ab, m, sd, x, sv, y) in enumerate(F.discs):
            a, b = W.disc(c, oc, r); f = lambda v: (np.abs(v) if ab else v) - m; k = np.float32(x / (2 * sd * sd)); far = np.minimum(np.abs(a - m), np.abs(a + m)) if ab else np.abs(a - m); F.raw.append((s, far))
            half = s + k * np.maximum(0, far - F.z[d] * F.room[c, oc, r]) ** 2; s = s + k * f(a + b) ** 2 + (np.float32(y / (2 * sv * sv)) * W.spread(c, oc) if y > .02 else 0); out += [half, s]
        return out
    F.z = [2.] * len(F.discs)
    F.room = {d[:3]: float(rows.v(d[0], d[1], 1, d[2]).std()) for d in F.discs}
    Z0 = stages(N); raw0 = F.raw; Z1 = stages(X); raw1 = F.raw; wf0 = [np.maximum(N.fold(c, o, ce, 0), N.fold(c, o, ce, 1)) for c, o, ce, h in loose]; wf1 = [np.maximum(X.fold(c, o, ce, 0), X.fold(c, o, ce, 1)) for c, o, ce, h in loose]
    nd = len(F.discs); tph = T_PHASE(2 * len(F.terms)); td = [t_disc(d[1], d[2]) for d in F.discs]
    # sort the random worlds by nothing: masks on 1.5M float32 are quick enough
    def cost(hs, L, full=False):
        order = sorted(range(len(hs)), key=lambda i: hs[i]); gate, pr = GATE0, 1.
        for j, i in enumerate(order):
            if hs[i] >= .4999: break
            gate += GATE1 * 2 * hs[i] if j == 0 else GATE2 * pr; pr *= (2 * hs[i]) ** 2
        m = np.ones(n, bool)
        for f, h in zip(wf0, hs): m &= f <= h
        a = m.sum() / n * share; ix = np.flatnonzero(m); t = tph; tot = max(1, len(ix)); ix = ix[Z0[0][ix] <= L[0]]; ph = len(ix) / tot
        for d in range(nd): t += td[d] * len(ix) / tot; ix = ix[Z0[1 + 2 * d][ix] <= L[d + 1]]; t += td[d] * len(ix) / tot; ix = ix[Z0[2 + 2 * d][ix] <= L[d + 1]]
        t += T_END * (len(ix) + .5) / tot; ps = gate + a * 1000 * t
        return (ps, gate, a, ph, t, len(ix) / tot) if full else ps
    def hit(hs, L, Zs=None, wfs=None):
        Zs, wfs = Zs or Z1, wfs or wf1; m = np.ones(len(Zs[0]), bool)
        for f, h in zip(wfs, hs): m &= f <= h
        m &= Zs[0] <= L[0]
        for d in range(nd): m &= (Zs[1 + 2 * d] <= L[d + 1]) & (Zs[2 + 2 * d] <= L[d + 1])
        return m
    # from three places, loose to tight, each limit and window in turn, on the first 400,000 random worlds; the best one goes on with all of them
    def climb(hs, L, best, rounds):
        moved = True
        while moved and rounds > 0:
            moved = False; rounds -= 1
            for i in [100 + j for j in range(len(hs))] + list(range(nd + 1)):
                grid = np.quantile(wf1[i - 100] if i >= 100 else Z1[2 * i], [.15, .25, .35, .45, .55, .65, .72, .79, .85, .9, .94, .97, .99, 1.]) * 1.01; grid = list(np.minimum(grid, .5)) + [.5] if i >= 100 else list(grid)
                if i < 100: at = float((Z1[2 * i] <= L[i]).mean()); grid += [float(np.quantile(Z1[2 * i], min(1., max(0., at + d)))) for d in (-.03, .03)]
                for x in grid:
                    hh, LL = list(hs), list(L)
                    if i >= 100: hh[i - 100] = max(MINHALF, min(float(x), loose[i - 100][3])) if x < .5 else loose[i - 100][3]
                    else: LL[i] = float(x)
                    r = hit(hh, LL).mean() / cost(hh, LL)
                    if r > best * 1.003: best, hs, L, moved = r, hh, LL, True
        return hs, L, best
    full = n; keepf = (Z0, wf0); n = 400000; Z0 = [z[:n] for z in Z0]; wf0 = [f[:n] for f in wf0]; tries = []
    for q in (.98, .85, .7):
        hs = [max(MINHALF, float(np.quantile(f, q))) for f in wf1]; L = [float(np.quantile(Z1[2 * d], q)) for d in range(nd + 1)]; tries.append(climb(hs, L, hit(hs, L).mean() / cost(hs, L), 4))
    hs, L, best = max(tries, key=lambda t: t[2]); n = full; Z0, wf0 = keepf; hs, L, best = climb(hs, L, hit(hs, L).mean() / cost(hs, L), 2)
    for d in [d for _ in (0, 1) for d in range(nd)]:   # how much room each first stack leaves the second
        c, oc, r, ab, m, sd, x, sv, y = F.discs[d]; k = np.float32(x / (2 * sd * sd)); keep = (F.z[d], Z0[1 + 2 * d], Z1[1 + 2 * d])
        for z in (0., .5, 1., 1.5, 2., 2.5):
            Z0[1 + 2 * d], Z1[1 + 2 * d] = (s + k * np.maximum(0, far - z * F.room[c, oc, r]) ** 2 for s, far in (raw0[d], raw1[d])); v = hit(hs, L).mean() / cost(hs, L)
            if v > best * 1.002: best = v; keep = (z, Z0[1 + 2 * d], Z1[1 + 2 * d])
        F.z[d], Z0[1 + 2 * d], Z1[1 + 2 * d] = keep
    hs, L, best = climb(hs, L, best, 2)
    # then all of it together (sunflower plains' search): the climb moves one number at a time and stops early
    J = int(opt.get('joint', 0)); was = best; jg = np.random.default_rng(seed + 100); acc = [0, 0]
    half = lambda d, R: R[d][0] + np.float32(F.discs[d][6] / (2 * F.discs[d][5] ** 2)) * np.maximum(0, R[d][1] - F.z[d] * F.room[F.discs[d][:3]]) ** 2
    for it in range(J):   # every window, limit, room and (one move in eight) weight together, steps in the wanted worlds' quantiles
        sc = 1.25 - it / J
        if it % 8 == 7:
            keepw = (list(F.terms), list(F.discs), Z0, Z1, raw0, raw1); q = [float((Z1[2 * i] <= L[i]).mean()) for i in range(nd + 1)]; j = int(jg.integers(len(F.terms) + nd)); f = float(np.exp(jg.normal() * .35 * sc))
            if j < len(F.terms): F.terms[j] = (*F.terms[j][:3], F.terms[j][3] * f)
            elif jg.random() < .5: d = F.discs[j - len(F.terms)]; F.discs[j - len(F.terms)] = (*d[:6], d[6] * f, *d[7:])
            else: d = F.discs[j - len(F.terms)]; F.discs[j - len(F.terms)] = (*d[:4], d[4] + float(jg.normal()) * .4 * sc * d[5], *d[5:])   # (its centre)
            Z0 = stages(N); raw0 = F.raw; Z1 = stages(X); raw1 = F.raw; LL = [float(np.quantile(Z1[2 * i], min(1., q[i] + 1e-4))) for i in range(nd + 1)]; v = hit(hs, LL).mean() / cost(hs, LL)
            if v > best: best, L = v, LL; acc[1] += 1
            else: F.terms, F.discs, Z0, Z1, raw0, raw1 = keepw
            continue
        hh, LL = list(hs), list(L); zz = list(F.z); d = -1; hold = None
        for i in range(len(hh)):
            if jg.random() < .4: q = min(1., max(.02, float((wf1[i] <= hh[i]).mean()) + jg.normal() * .05 * sc)); hh[i] = loose[i][3] if q >= .999 else max(MINHALF, min(float(np.quantile(wf1[i], q)), loose[i][3]))
        for i in range(nd + 1):
            if jg.random() < .4: q = min(1., max(.02, float((Z1[2 * i] <= LL[i]).mean()) + jg.normal() * .05 * sc)); LL[i] = float(np.quantile(Z1[2 * i], q))
        if jg.random() < .3: d = int(jg.integers(nd)); F.z[d] = min(3., max(0., F.z[d] + jg.normal() * .5 * sc)); hold = (Z0[1 + 2 * d], Z1[1 + 2 * d]); Z0[1 + 2 * d], Z1[1 + 2 * d] = half(d, raw0), half(d, raw1)
        v = hit(hh, LL).mean() / cost(hh, LL)
        if v > best: best, hs, L = v, hh, LL; acc[0] += 1
        elif d >= 0: F.z = zz; Z0[1 + 2 * d], Z1[1 + 2 * d] = hold
    if J and say: print(f'  joint search, {J} moves: {1e3 * was:.2f} to {1e3 * best:.2f}, taken {acc[0]} and {acc[1]} of weights')
    if say: print('  found from loose, middle, tight: ' + ' '.join('%.2f' % (1e3 * t[2]) for t in tries) + '; in the end %.2f, z ' % (1e3 * best) + ' '.join('%g' % z for z in F.z))
    F.hs, F.L = hs, L; F.score = best; F.info = cost(hs, L, True); F.recall = hit(hs, L).mean(); F.by = lambda T: hit(hs, L, stages(World(T)), [np.maximum(World(T).fold(c, o, ce, 0), World(T).fold(c, o, ce, 1)) for c, o, ce, h in loose])
    return F

def text(F, radius):
    out = [f'gate {NAME[c]} {o} {ce:.3f} {h:.3f}' for (c, o, ce, _), h in zip(F.loose, F.hs) if h < .4999]
    out.append(f'phasecost {F.L[0]:.3f} ' + ' '.join(f'{NAME[c]} {o} {ce:.1f} {w:.3f}' for c, o, ce, w in F.terms))
    for (c, oc, r, ab, m, sd, x, sv, y), l, z in zip(F.discs, F.L[1:], F.z):
        if r == 'q': r = (3,)
        out.append(f'disc {NAME[c]} {",".join(map(str, oc))} {m:.4f} {sd / np.sqrt(x):.4f} ' + (f'{WIDE[int(r[1])] * radius:.0f}:g' if r[0] == 'g' else ','.join(f'{FRAC[i] * radius:.0f}:8' if i else '0:1' for i in r)) + (' abs' if ab else '') + f' <= {l:.3f}' + (f' z={z:g}' if z != 2 else '') + (f' var={sv / np.sqrt(y):.4f}' if y > .02 else ''))
    return '\n'.join(out) + '\n'

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if '=' not in x]; opt = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x); biome, null, out, ladder, *files = a; say = not int(opt.get('quiet', 0)); nd = int(opt.get('discs', 5)); radius = float(opt['radius']); T_END = float(opt.get('tend', T_END)); MINHALF = float(opt.get('minhalf', 0)); ds = DSCALE = float(opt.get('dscale', 1)); RADIUS = radius; T_PHASE = (lambda f, c: (lambda n: c + .02 * n) if c else (lambda n: ds * f(n)))(T_PHASE, float(opt.get('tphase', 0))); T_OCT = (lambda f: lambda p: ds * f(p))(T_OCT)
    if 'gate' in opt: GATE0, GATE1, GATE2 = (float(v) for v in opt['gate'].split(','))
    ONLY = opt.get('only', ONLY); rows = Rows(null); runs, tabs, fam, lnp = [], [], [], []; x = float(opt.get('x', 0)); GR = [int(v) for v in opt['groups'].split(',')] if 'groups' in opt else [len(files)]; of = [g for g, k in enumerate(GR) for _ in range(k)]; XS = [float(v) for v in opt['xs'].split(',')] if 'xs' in opt else [x] * len(GR); grp = []
    for i, f in enumerate(files):
        x = XS[of[i]]
        r = Rows(f.split(':')[0]); t = None
        if ':' in f: lines = open(f.split(':')[1]).read().split(); t = (lines[0].split(','), np.array([[float(v) for v in l.split(',')] for l in lines[1:]])); m = t[1][:, t[0].index('exact')] >= x; r.a = r.a[m]; r.n = len(r.a); t = (t[0], t[1][m])
        m = re.findall(r'ln P (-?[\d.]+), exact', open(f.split(':')[2]).read()) if f.count(':') > 1 else []; lnp.append(float(m[-1]) if m else 0.)
        if r.n < 5: lnp.pop(); continue
        grp.append(of[i]); runs.append(r); tabs.append(t); fam.append(np.full(r.n, len(runs)) if float(opt.get('byrun', 1)) else len(runs) * 1000000 + t[1][:, 0].astype(int))
    fam = np.unique(np.concatenate(fam), return_inverse=True)[1]; R = int(fam.max()) + 1; big = R >= 24; sm = int(opt.get('smooth', 0 if big else 1))
    lnp = np.array(lnp); grp = np.array(grp); wr = np.exp(float(opt.get('temper', .5)) * (lnp - lnp.max())); wr = sum(np.where(grp == g, wr, 0) / wr[grp == g].sum() for g in set(grp)); src = np.repeat(np.arange(len(runs)), [r.n for r in runs]); W = wr[src] / np.array([r.n for r in runs])[src]; allrows = np.concatenate([r.a for r in runs])
    print('runs: ' + ', '.join(f'{r.n} worlds ln P {p:.1f} weight {w:.2f}' for r, p, w in zip(runs, lnp, wr / wr.sum())))
    def join(m):   # the worlds m, drawn by their runs' weights
        i = np.flatnonzero(m); j = np.random.default_rng(3).choice(i, 1500, p=W[i] / W[i].sum()); q = Rows.__new__(Rows); q.a = allrows[j]; q.i, q.n, q.oct, q.src = runs[0].i, len(q.a), runs[0].oct, j; q.run = np.unique(fam[j], return_inverse=True)[1]; return q
    every = np.ones(len(fam), bool); S = join(every); F = fit(rows, S, sm, nd, int(opt.get('seed', 1)), say); ps, gate, area, ph, t, end = F.info; held = []
    if R > 1:
        part = np.argsort(np.argsort(-lnp)) % 2 if R == len(runs) else np.random.default_rng(5).permutation(R) % 2
        for i in ((0, 1) if int(opt.get('check', 1)) else ()): m = part[fam] != i; f = fit(rows, join(m), sm, nd, 1, False); held.append((f.recall, f.by(join(~m)).mean(), f.info[0]))
    print(f'{biome} {x:g}M: {len(allrows)} worlds, {R} independent, recall {F.recall:.2f} at {ps:.0f} ps an index ({1e3 / ps:.1f}e9 seeds/s): gate {gate:.0f}, gated {area:.2e}, phases pass {ph:.2f}, {t:.2f} ns a gated seed, {end:.1e} left; recall / time {1e3 * F.recall / ps:.2f}'
          + ('; fitted on half the ancestors: ' + ', '.join('%.2f there, %.2f on the others (/ time %.2f)' % (a, b, 1e3 * b / c) for a, b, c in held) if held else ''))
    if len(GR) > 1: print('found of each target: ' + ', '.join(f'{XS[g]:g}M %.3f' % F.by(S)[grp[src[S.src]] == g].mean() for g in range(len(GR))))
    head, floods, tail, seen = [], [], [], False
    lad = []
    if tabs[0] is not None:   # the ladder: every step at the size that `lose` of the wanted worlds do not reach there, coarse ones too where that is .04 X or more: most seeds left hold a small patch
        T = np.concatenate([t[1] for t in tabs])[S.src]; h = tabs[0][0]; kept = F.by(S); T = T[kept] if kept.sum() > 300 else T; lose = float(opt.get('lose', .015)); alive = np.ones(len(T), bool); last = 0.
        for c in ('128c8lp8n2', '128c8lp8n1', '64c8lp8n1', '64c8', '32c8', '16c8', '8c8', '4c8'):   # (lattice 128 with near=2 first: of the coarse steps it keeps big patches best)
            v = T[:, h.index(c)] / T[:, h.index('exact')] * x; q = min(float(np.quantile(v, lose)), .85 * x)   # (relative to each world's exact size; at most .85 X: the sampler chose its worlds by one of these steps, so they all reach X there)
            print(f'  {c:11s} size / exact at 0.5 1 3 10 50%: ' + ' '.join('%.2f' % (z / x) for z in np.quantile(v, [.005, .01, .03, .1, .5])), end='')
            if q < max(.04 * x, 1.1 * last) or ('lp' in c and any('lowpass' in y for y in lad)) or (c == '64c8' and any('lowpass' in y for y in lad)): print(); continue
            alive &= v >= q; last = q; lad.append('flood ' + c.split('c')[0] + ' conn8' + (f' lowpass=-{c.split("lp")[1][0]} near={c.split("n")[-1]}' if 'lp' in c else ' near=2' if int(c.split('c')[0]) >= 8 else '') + f' {q:.4g}'); print('   taken')
        print(f'  ladder keeps {alive.mean():.3f} of them'); lad += [f'candidate {x:g}', f'window {int(8 * radius)}']
    for l in open(ladder):
        t = l.split('#')[0].split()
        if t and t[0] in ('gate', 'cut', 'look', 'phasesum', 'cascade', 'origin', 'phasecost', 'disc'): seen = True; continue
        (floods if t and t[0] in ('flood', 'candidate', 'window') else tail if seen else head).append(l)
    open(out, 'w').write(''.join(l for l in head if not l.startswith('#')) + text(F, radius) + ('\n'.join(lad) + '\n' if lad else ''.join(floods)) + ''.join(tail)); print(text(F, radius), end='')
