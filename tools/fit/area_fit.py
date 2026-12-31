#!/usr/bin/env python3
"""tools/fit/area_fit.py: a (0, 0) profile whose stages score the soft area of good climate around the origin (areagrid, areachannel and area lines, core/profile.hpp).

usage: area_fit.py OLD.prof NULL.grid OUT.prof X.grid[:X.csv]... x=X [grids=s1.5,s1.8,d1.5,d2.1,c2.1] [chans=5] [areas=8] [cpoint=.17] [cstage=3] [tend=450] [loose=1.5] [quiet=0] [split=N]
  OLD.prof: its gate windows (the centres), phasecost terms (their weights) and floods are kept; NULL.grid: tools/fit/gridfeat.cpp 'gate' of random seeds within looser windows
  (NULL.grid.amps: the octaves' amplitudes; NULL.grid.share: the share of seeds that pass those windows); X.grid: worlds with a patch of X at the origin (tools/fit/gridfeat.cpp 'synth'),
  one file a run; X.csv: tools/fit/cardsample.cpp's table of the same worlds (a world counts only if its exact size is X or more).
  split: every X.grid is N runs, its rows in N lots (real patches: any split holds them apart).
  grids: b0, b1 ..: the blurred 3 x 3 centres of files made with BLURS= (tools/fit/gridfeat.cpp), an areablur profile; or point sets to try: s = .3 R apart, d = the same as a chessboard's black squares, c = .6 R apart; then the reach in R.
  cpoint, cstage: ns a point and a stage takes on a GTX 1080 Ti (core/gpu/cudacuts.cu's area_kernel); tend: ns a seed past the areas costs (origin test and floods).

The score: S = -log mean over the points of exp(-sum over channels (v - CENTRE)^2 / (2 WIDTH^2)) for the channels' sums over their area octaves; a stage that lacks some of
them takes the expectation over those (their variance from the y-phases). Centres and widths by logistic regression of the X worlds against the random ones, at full depth.
The order of the octaves greedily by what each turns down per ns; the limits and the gate windows by a climb on X worlds found per ns, the runs weighed alike.
The fit is done on half the runs and checked on the other half, then done on all of them."""
import sys, os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from scipy.optimize import minimize

NAME = {'t': 'temperature', 'h': 'humidity', 'c': 'continentalness', 'e': 'erosion', 'w': 'weirdness'}; CODE = {v: k for k, v in NAME.items()}
OCTS = {'t': [10, 8], 'h': [8, 7], 'c': [9, 8, 7, 6, 5], 'e': [9, 8, 6, 5], 'w': [7, 6, 5]}; NGRID = {'t': 2, 'h': 2, 'c': 2, 'e': 2, 'w': 3}; G = 15
GATE0, GATE1, GATE2 = 24., 40., 35.   # ps an index (tools/fit/origin_fit.py)
T_PHASE = lambda n: .15

BLURS = []   # (step, blur) in RADIUS, from NULL.grid.amps: the file then holds blurred octaves at 3 x 3 centres for each pair (grids=b0,b1,..: an areablur profile)
def columns():   # the grid file's layout (tools/fit/gridfeat.cpp)
    pc, i = {}, 0
    for c in OCTS:
        for o in OCTS[c]: pc[c, -o] = i; i += 2
    gc = {}
    for c in OCTS:
        for j in range(NGRID[c]):
            for k in (0, 1): gc[c, -OCTS[c][j], k] = i; i += 9 * len(BLURS) if BLURS else G * G
    return pc, gc, i
PC, GC, WIDTH = columns()
def load(f):
    h = np.fromfile(f, np.int32, 2); assert h[1] == WIDTH, (f, h); return np.memmap(f, np.float16, 'r', 8, (int(h[0]), int(h[1])))
fold = lambda p, c: np.abs((p - c + .5) % 1 - .5); smooth = lambda d: (2 * d) ** 2 * (3 - 4 * d)
def fade(f): return f ** 3 * (f * (f * 6 - 15) + 10)
VA, VB = 1.25 * 0.0593850593850594 * 0.7835497835497835, 0.75 * 0.7835497835497835 ** 2
def avar(f, blur=0., o=0):   # (blurred over so many quarts: core/profile.hpp area_var_of)
    va, vb = VA, VB
    if blur: s = np.sqrt((blur * 2. ** o) ** 2 + TAU2); x0, x1 = 1 / (2 * np.sqrt(np.pi) * s), TAU2 ** 2 / (4 * np.sqrt(np.pi) * s ** 3); va, vb = 1.25 * x1 * x0, .75 * x0 * x0
    t = fade(f); a, b = (1 - t) ** 2, t ** 2; return va * (a + b) + vb * (a * f * f + b * (1 - f) ** 2)
TAU2 = 2 * (1 / 3 - 6 / 8 + 15 / 7 - 10 / 6)
def corners(step, blur, o): f = 2. ** o; return (2 * (int(np.ceil(step * f)) + max(1, int(np.ceil(1.8 * np.sqrt((blur * f) ** 2 + TAU2)))))) ** 2   # of a stage's lattice

def pointset(name):   # (x, z) in grid units, in core/profile.hpp's order (z outer); the grid's step in units, the reach in units
    if name[0] == 'b': b = BLURS[int(name[1:])]; return ([(x, z) for z in (-1, 0, 1) for x in (-1, 0, 1)] if b[0] else [(0, 0)]), b[0], b[0] * 1.42
    kind, reach = name[0], float(name[1:]); st = 2 if kind == 'c' else 1; m = int(reach / .3 / st + 1e-6); out = []
    for z in range(-m, m + 1):
        for x in range(-m, m + 1):
            if (x * x + z * z) * (.3 * st) ** 2 <= reach ** 2 * 1.0001 and (kind != 'd' or not ((x + z) & 1)) and abs(x * st) <= 7 and abs(z * st) <= 7: out.append((x * st, z * st))
    return out, st, reach / .3

class Worlds:   # rows of a grid: y-phases, and per (channel, octave, stack) the values at the chosen points
    def __init__(self, A, rows, pts, keys, blur=-1):
        self.n = len(rows); idx = np.array([(z + 7) * G + (x + 7) for x, z in pts]) if blur < 0 else 9 * blur + np.array([(z + 1) * 3 + x + 1 for x, z in pts]); self.ph = np.empty((self.n, PC['w', -5] + 2), np.float32); self.v = {k: np.empty((self.n, len(pts)), np.float32) for k in keys}
        for a in range(0, self.n, 4000):
            R = np.asarray(A[rows[a:a + 4000]], dtype=np.float32); self.ph[a:a + 4000] = R[:, :PC['w', -5] + 2]
            for k in keys: self.v[k][a:a + 4000] = R[:, GC[k] + idx]
    def phase(self, c, o, k): return self.ph[:, PC[c, o] + k]
    def head(self, m): w = Worlds.__new__(Worlds); w.n = min(m, self.n); w.ph = self.ph[:w.n]; w.v = {k: a[:w.n] for k, a in self.v.items()}; return w

def area_term(v, centre, w2, width2, ab):
    e = (np.abs(v) if ab else v) - centre; t = .5 * np.log(w2 / width2) + e * e / (2 * w2)
    return t - np.log1p(np.exp(-2 * np.abs(v) * centre / w2)) if ab else t

class Model:
    def __init__(self, chans, steps, amps, blur=0.): self.blur = blur; self.chans, self.steps, self.amps = chans, steps, amps   # chans: [(c, centre, width, abs)]; steps: [(c, octave)]
    def var1(self, W, c, o, k): return self.amps[c, o] ** 2 * avar(W.phase(c, o, k), self.blur, o)
    def run(self, W, base):   # S after the phases and after each stack of each step, as the engine makes it (core/look.hpp areas_pass)
        ci = {c[0]: i for i, c in enumerate(self.chans)}
        def left(c, frm, side): return sum(self.var1(W, cc, o, k) for i, (cc, o) in enumerate(self.steps) if cc == c and i >= frm for k in (0, 1) if i > frm or side < 0 or side == k) + np.zeros(W.n)
        rest = base + sum(area_term(0., ce, wd * wd + left(c, 0, -1), wd * wd, ab) for c, ce, wd, ab in self.chans); out = [rest.copy()]; sums, var = {}, {}
        for i, (c, o) in enumerate(self.steps):
            v0, v1 = self.var1(W, c, o, 0), self.var1(W, c, o, 1); first = np.where(v0 >= v1, 0, 1); ce, wd, ab = self.chans[ci[c]][1:]
            if c not in sums: rest = rest - area_term(0., ce, wd * wd + left(c, i, -1), wd * wd, ab); sums[c] = 0.
            for half in (0, 1):
                side = first if half == 0 else 1 - first; sums[c] = sums[c] + np.where(side[:, None] == 0, W.v[c, o, 0], W.v[c, o, 1])
                var[c] = (np.where(first == 0, v1, v0) if half == 0 else 0.) + left(c, i + 1, -1); tot = 0.
                for cc in sums: ce2, wd2, ab2 = self.chans[ci[cc]][1:]; tot = tot + area_term(sums[cc], ce2, wd2 * wd2 + var[cc][:, None], wd2 * wd2, ab2)
                lo = tot.min(1); out.append(rest + lo - np.log(np.exp(-(tot - lo[:, None])).mean(1)))
        return out

def logistic_fit(A0, A1, chans_ab):   # centres and widths of the full-depth score: A rows x points x channels
    A0, A1 = A0.copy(), A1.copy()
    for i, ab in enumerate(chans_ab):
        if ab: A0[:, :, i] = np.abs(A0[:, :, i]); A1[:, :, i] = np.abs(A1[:, :, i])
    nf = A0.shape[2]; m, sd = np.median(A1, (0, 1)), A1.std((0, 1)) + 1e-3; h = np.ones(len(A0), bool)
    def sc(A, k, mu): s = ((A - mu) ** 2) @ k; lo = s.min(1, keepdims=True); e = np.exp(-(s - lo)); return lo[:, 0] - np.log(e.mean(1)), e / e.sum(1, keepdims=True)
    def f(t):
        k, mu = t[1:1 + nf] / sd ** 2, m + t[1 + nf:] * sd; g = np.zeros_like(t); B0 = A0[h]; z, Wt = [], []
        for B in (B0, A1): s, w = sc(B, k, mu); z.append(s); Wt.append(w)
        a0, a1 = z[0] + t[0], z[1] + t[0]; l = np.logaddexp(0, -a0).mean() + np.logaddexp(0, a1).mean()
        g0, g1 = -1 / (1 + np.exp(np.clip(a0, -50, 50))) / len(a0), 1 / (1 + np.exp(np.clip(-a1, -50, 50))) / len(a1); g[0] = g0.sum() + g1.sum()
        for B, w, q in ((B0, Wt[0], g0), (A1, Wt[1], g1)): d = B - mu; wq = w * q[:, None]; g[1:1 + nf] += np.einsum('ip,ipf->f', wq, d * d) / sd ** 2; g[1 + nf:] += -2 * np.einsum('ip,ipf->f', wq, d) * k * sd
        g[1:] += 2e-3 * t[1:]; return l + 1e-3 * (t[1:] ** 2).sum(), g
    t = np.concatenate([[0.], np.full(nf, .5), np.zeros(nf)])
    for _ in range(3):
        t = minimize(f, t, jac=True, bounds=[(None, None)] + [(0, None)] * nf + [(-3, 3)] * nf, method='L-BFGS-B', options={'maxiter': 150}).x
        k, mu = t[1:1 + nf] / sd ** 2, m + t[1 + nf:] * sd; s0, s1 = sc(A0, k, mu)[0], sc(A1, k, mu)[0]; h = s0 <= np.quantile(s1, .9)
        if h.sum() < 300: break
    return k, mu

def main():
    a = [x for x in sys.argv[1:] if '=' not in x]; opt = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x); old, nullf, outf, *xs = a; say = not int(opt.get('quiet', 0))
    X = float(opt['x']); R = (X * 1e6 / np.pi) ** .5 / 4; cpoint, cstage, tend = float(opt.get('cpoint', .17)), float(opt.get('cstage', 3.)), float(opt.get('tend', 450.)); nareas = int(opt.get('areas', 8))
    amps = {}; step0 = None
    for l in open(nullf + '.amps'):
        t = l.split()
        if t[0] == 'step': step0 = float(t[1])
        elif t[0] == 'blur': BLURS.append((float(t[1]), float(t[2])))
        else: amps[t[0], int(t[1])] = float(t[2])
    if BLURS: NGRID['c'] = 3; q = columns(); GC.clear(); GC.update(q[1]); globals()['WIDTH'] = q[2]
    share_loose = float(open(nullf + '.share').read().split()[0])
    gate, terms, head, floods = [], [], [], []
    for l in open(old):
        t = l.split('#')[0].split()
        if not t: continue
        if t[0] == 'gate': gate.append((CODE[t[1]], int(t[2]), float(t[3]), float(t[4])))
        elif t[0] == 'phasecost': terms = [(CODE[t[i]], int(t[i + 1]), float(t[i + 2]), float(t[i + 3])) for i in range(2, len(t), 4)]
        elif t[0] in ('flood', 'candidate', 'window'): floods.append(l)
        elif t[0] in ('target', 'world', 'region', 'y', 'seeds', 'cascade') : head.append(l)
    lf = float(opt.get('loose', 1.5)); loose = [(c, o, ce, min(.5, lf * h)) for c, o, ce, h in gate]   # (as the windows the null seeds were drawn from)
    N = load(nullf); runs = []
    for f in xs:
        g, csv = (f.split(':') + [None])[:2]; A = load(g); keep = np.ones(A.shape[0], bool)
        if csv:
            L = open(csv).read().split(); h = L[0].split(','); ex = np.array([float(l.split(',')[h.index('exact')]) for l in L[1:]])
            if len(ex) >= A.shape[0]: sel = (np.arange(A.shape[0]) * len(ex)) // A.shape[0]; keep = ex[sel] >= X   # (tools/fit/synth_cat.py's picks; sizes in M blocks^2)
        runs.append((A, np.flatnonzero(keep)))
    if int(opt.get('split', 0)): runs = [(A, i) for A, ix in runs for i in np.array_split(ix, int(opt['split']))]   # (real patches: each lot of rows for a run)
    runs = [r for r in runs if len(r[1]) >= 5]
    if say: print(f'X {X:g}M, R {R:.0f} quarts; {len(runs)} runs, worlds a run ' + ' '.join(str(len(r[1])) for r in runs) + f'; {N.shape[0]} random worlds within windows {lf:g} x the old ({share_loose:.3e} of all)', flush=True)
    cand = cand_all = [(c, -OCTS[c][j]) for c in 'tcehw' for j in range(NGRID[c] if c != 'w' or BLURS else 2)]
    keys = [(c, o, k) for c, o in cand for k in (0, 1)]
    def phase_base(W): return sum(w * smooth(fold(W.phase(c, o, k), ce)) for c, o, ce, w in terms for k in (0, 1)) + np.zeros(W.n) if terms else np.zeros(W.n)
    def gate_cost(hs):
        order = sorted(range(len(hs)), key=lambda i: hs[i]); g, pr = GATE0, 1.
        for j, i in enumerate(order):
            if hs[i] >= .4999: break
            g += GATE1 * 2 * hs[i] if j == 0 else GATE2 * pr; pr *= (2 * hs[i]) ** 2
        return g
    def fit(run_ids, grid, say):
        pts, st, reach = pointset(grid); bi = int(grid[1:]) if grid[0] == 'b' else -1; blur = BLURS[bi][1] * R if bi >= 0 else 0.
        cand = [q for q in cand_all if not blur or blur * 2. ** q[1] <= 4.4]; Wx = [Worlds(runs[r][0], runs[r][1], pts, keys, bi) for r in run_ids]; nN = min(N.shape[0], 40000); Wn = Worlds(N, np.arange(nN), pts, keys, bi)
        tst = (lambda s, half: cstage + cpoint * len(pts)) if not blur else (lambda s, half: (1.9 + .011 * corners(BLURS[bi][0] * R, blur, s[1]), 1.6 + .009 * corners(BLURS[bi][0] * R, blur, s[1]))[half])   # ns: a stage of one octave and stack
        # channels: full-depth sums of each channel's area octaves (both stacks)
        full = lambda W, c: sum(W.v[c, o, k] for cc, o in cand if cc == c for k in (0, 1))
        chans = list(dict.fromkeys(c for c, o in cand)); A1 = np.concatenate([np.stack([full(W, c) for c in chans], 2) for W in Wx]); A0 = np.stack([full(Wn, c) for c in chans], 2)
        k, mu = logistic_fit(A0[:20000], A1, [c == 'w' for c in chans]); keep = [i for i in np.argsort(-k * A1.std((0, 1)) ** 2) if k[i] > 1e-3][:int(opt.get('chans', 5))]
        ch = [(chans[i], float(mu[i]), float((2 * k[i]) ** -.5), chans[i] == 'w') for i in keep]
        if say: print(f'  {grid} ({len(pts)} points): channels ' + ', '.join(f'{NAME[c]} {m:.3f} +- {w:.3f}' for c, m, w, _ in ch), flush=True)
        steps_all = [(c, o) for c, o in cand if c in [q[0] for q in ch]]
        # the order: greedily, the step whose two stacks turn down most of what is left per ns, at 90% of the X worlds left
        b0n = phase_base(Wn); b0x = [phase_base(W) for W in Wx]; order = []; Wg = Wn.head(15000); b0g = b0n[:Wg.n]
        while len(order) < min(nareas, len(steps_all)):
            best = None
            for s in steps_all:
                if s in order: continue
                M = Model(ch, order + [s] + [q for q in steps_all if q not in order and q != s], amps, blur); sn = M.run(Wg, b0g); sx = np.concatenate([M.run(W, b) [2 * len(order) + 2] for W, b in zip(Wx, b0x)])
                q = np.quantile(sx, .9); p = (sn[2 * len(order) + 2] <= q).mean() + 1e-5; val = -np.log(p) / (tst(s, 0) + tst(s, 1) if blur else 1.)
                if best is None or val > best[0]: best = (val, s)
            order.append(best[1])
        M = Model(ch, order, amps, blur); Sn = M.run(Wn, b0n); Sx = [M.run(W, b) for W, b in zip(Wx, b0x)]; ns = len(Sn)
        wn, wx = [np.maximum(fold(Wn.phase(c, o, 0), ce), fold(Wn.phase(c, o, 1), ce)) for c, o, ce, h in loose], [[np.maximum(fold(W.phase(c, o, 0), ce), fold(W.phase(c, o, 1), ce)) for c, o, ce, h in loose] for W in Wx]
        def value(hs, L, full_=False):
            m = np.ones(Wn.n, bool)
            for f, h in zip(wn, hs): m &= f <= h
            share = share_loose * m.mean(); ix = np.flatnonzero(m); tot = max(1, len(ix)); t = T_PHASE(2 * len(terms) + 2 * sum(1 for s in order)) + 1.
            for s in range(ns):
                ix = ix[Sn[s][ix] <= L[s]]
                if s < ns - 1: t += tst(order[s // 2], s % 2) * len(ix) / tot
            t += tend * (len(ix) + .5) / tot; cost = gate_cost(hs) + share * 1000 * t
            rec = []
            for W, S, f in zip(Wx, Sx, wx):
                ok = np.ones(W.n, bool)
                for ff, h in zip(f, hs): ok &= ff <= h
                for s in range(ns): ok &= S[s] <= L[s]
                rec.append(ok.mean())
            r = float(np.mean(rec)); return (r / cost, r, cost, share, len(ix) / tot) if full_ else r / cost
        hs = [h for c, o, ce, h in loose]
        L = [float(np.quantile(np.concatenate([S[s] for S in Sx]), .97)) for s in range(ns)]; best = value(hs, L)
        for rnd in range(4):
            moved = False
            for i in list(range(ns)) + [100 + j for j in range(len(hs))]:
                if i >= 100: grid_ = [min(.5, max(.02, x)) for x in np.quantile(np.concatenate([f[i - 100] for f in wx]), [.5, .6, .7, .8, .85, .9, .94, .97, .99, 1.])] + [loose[i - 100][3]]
                else: allv = np.concatenate([S[i] for S in Sx]); at = float((allv <= L[i]).mean()); grid_ = list(np.quantile(allv, [.3, .45, .6, .7, .8, .86, .9, .93, .96, .98, .99, 1.])) + [float(np.quantile(allv, min(1, max(0, at + d)))) for d in (-.02, .02)]
                for x in grid_:
                    hh, LL = list(hs), list(L)
                    if i >= 100: hh[i - 100] = min(float(x), loose[i - 100][3])
                    else: LL[i] = float(x)
                    v = value(hh, LL)
                    if v > best * 1.002: best, hs, L, moved = v, hh, LL, True
            if not moved: break
        F = value(hs, L, True); return dict(grid=grid, pts=pts, st=st, ch=ch, order=order, hs=hs, L=L, score=F[0], recall=F[1], cost=F[2], share=F[3], left=F[4], model=M, blur=blur, bi=bi)
    def check(F, run_ids):   # the fit's recall on other runs
        pts = F['pts']; rec = []
        for r in run_ids:
            W = Worlds(runs[r][0], runs[r][1], pts, keys, F['bi']); S = F['model'].run(W, phase_base(W)); ok = np.ones(W.n, bool)
            for (c, o, ce, _), h in zip(loose, F['hs']): ok &= (fold(W.phase(c, o, 0), ce) <= h) & (fold(W.phase(c, o, 1), ce) <= h)
            for s in range(len(S)): ok &= S[s] <= F['L'][s]
            rec.append(ok.mean())
        return float(np.mean(rec))
    grids = opt.get('grids', 's1.5,s1.8,d1.5,d2.1,c2.1').split(','); ids = list(range(len(runs))); half = [ids[0::2], ids[1::2]]; res = []
    for gname in grids:
        fs = [fit(h, gname, False) for h in half]; held = [check(f, half[1 - i]) for i, f in enumerate(fs)]; F = fit(ids, gname, say)
        res.append((np.mean([h / f['cost'] for h, f in zip(held, fs)]), F, held, fs))
        if say: print(f'  {gname}: recall {F["recall"]:.3f} at {F["cost"]:.1f} ps an index ({F["share"]:.2e} gated, {F["left"]:.1e} of them left): {1e3 * F["score"]:.3f}; fitted on halves: ' + ', '.join(f'{f["recall"]:.3f} there, {h:.3f} on the other half (/ time {1e3 * h / f["cost"]:.3f})' for f, h in zip(fs, held)), flush=True)
    score, F, held, fs = max(res, key=lambda r: r[0])
    unit = F['st'] * R if F['blur'] else .3 * R; st_q = (unit or 1000.) if F['blur'] else F['st'] * unit; reach_q = max(np.hypot(x, z) for x, z in F['pts']) * unit * 1.002   # (a margin: the next ring is at least 1% farther)
    out = [l for l in head] + [f'gate {NAME[c]} {o} {ce:.3f} {h:.3f}\n' for (c, o, ce, _), h in zip(loose, F['hs']) if h < .4999]
    if terms: out.append(f'phasecost {F["L"][0]:.3f} ' + ' '.join(f'{NAME[c]} {o} {ce:.1f} {w:.3f}' for c, o, ce, w in terms) + '\n')
    off = sum(m * m / (2 * w * w) for c, m, w, ab in F['ch']) if F['blur'] else 0.; F['L'] = [l - off for l in F['L']]   # (areablur takes every channel's term at 0 off S)
    if F['blur']: out.append(f'areablur {F["blur"]:.0f}\n')
    out.append(f'areagrid {st_q:.1f} {reach_q:.1f}{" diag" if F["grid"][0] == "d" else ""} <= {F["L"][0]:.3f}\n')
    out += [f'areachannel {NAME[c]} {m:.4f} {w:.4f}{" abs" if ab else ""}\n' for c, m, w, ab in F['ch']]
    out += [f'area {NAME[c]} {o} <= {F["L"][1 + 2 * i]:.3f} {F["L"][2 + 2 * i]:.3f}\n' for i, (c, o) in enumerate(F['order'])]
    out += floods
    src = [l for l in open(old) if l.startswith('#')]; a_, l_ = F['share'], F['left']; g_ = gate_cost(F['hs']); print(f'chosen {F["grid"]}: recall {F["recall"]:.3f}, {np.mean(held):.3f} held out, at {F["cost"]:.0f} ps an index: gate {g_:.0f}, gated {a_:.2e}, phases pass 1.0, {(F["cost"] - g_) / max(a_, 1e-12) / 1000:.2f} ns a gated seed, {l_:.1e} left; recall / time {1e3 * F["score"]:.2f}')
    hd = f'# {head[0].split()[1] if head else "?"} at (0, 0): soft-area stages fitted by tools/fit/area_fit.py at X = {X:g}M to {sum(len(r[1]) for r in runs)} worlds of {len(runs)} sampler runs; grid {F["grid"]}; fitted recall {F["recall"]:.3f} at {F["cost"]:.1f} ps an index; on held-out halves {held[0]:.3f}, {held[1]:.3f}\n'
    open(outf, 'w').write(hd + ''.join(out)); print(''.join(out), end='')

if __name__ == '__main__': main()
