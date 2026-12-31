"""Profiles from a survey (engines/survey.cpp): for one biome at (0, 0), which gate layers matter and where their
best phase is, how wide each window should be, which cut on the origin's octave parts keeps the tail, and the flood
thresholds from the record.

The data: every survey row is a (seed, biome, patch size) with the y-phases of the low octaves of every noise (both
stacks) and their part of the noise at the origin. Rows of large patches have weight 1; one seed in BASE has a row
whatever its patch (weight BASE), so the base rows stand for all seeds.

The model: P(the seed has a large patch of the biome at (0, 0)) as a logistic function of cos 2 pi p and sin 2 pi p
of each layer's phase, summed over the two stacks (the stacks are alike). A layer's effect is then a cos 2 pi (p - c)
with amplitude a = |(b_cos, b_sin)| and centre c, and a window of half-width h around c keeps
(I(h) / I(1/2))^2 of the large patches, I(h) = int_{-h}^{h} exp(a cos 2 pi t) dt, for a share (2h)^2 of the seeds."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .records import load as load_records

CHANNEL = {'t': 'temperature', 'h': 'humidity', 'c': 'continentalness', 'e': 'erosion', 'w': 'weirdness'}


def layer_columns(df: pd.DataFrame) -> list[str]:
    """layer names (e.g. 't-10') present in a survey table"""
    return [c[:-3] for c in df.columns if c.endswith('_pa')]


def best_size(df: pd.DataFrame) -> np.ndarray:
    v = np.zeros(len(df))
    for col in ('s64', 's32', 's16', 's8', 's4', 'exact'):
        x = df[col].to_numpy(dtype=float)
        v = np.where(x > 0, x, v)
    return v


@dataclass
class LayerFit:
    name: str
    amplitude: float      # of the cos 2 pi (p - c) effect on the log odds, per stack
    centre: float
    se: float             # standard error of the amplitude
    @property
    def channel(self) -> str: return CHANNEL[self.name[0]]
    @property
    def octave(self) -> int: return int(self.name[1:])


@dataclass
class Fit:
    biome: int
    y: int
    big: float
    n_big: int
    n_base: int
    layers: list = field(default_factory=list)
    parts: dict = field(default_factory=dict)   # layer -> (direction, threshold keeping 85% of the tail, share of seeds kept)


def _weighted_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Damped Newton's method with a small ridge (steps capped, so a near-separable sample cannot run away); returns
    coefficients and their standard errors."""
    X = np.column_stack([np.ones(len(X)), X]); b = np.zeros(X.shape[1])
    ridge = 1e-4 * np.eye(X.shape[1]); ridge[0, 0] = 0
    b[0] = math.log(max(1e-12, np.sum(w * y)) / max(1e-12, np.sum(w * (1 - y))))   # start at the base rate
    H = np.eye(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -40, 40)))
        g = X.T @ (w * (y - p)) - ridge @ b
        H = (X * (w * p * (1 - p))[:, None]).T @ X + ridge
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        n = np.max(np.abs(step))
        if n > 2: step *= 2 / n
        b += step
        if n < 1e-8:
            break
    cov = np.linalg.pinv(H)
    return b, np.sqrt(np.maximum(np.diag(cov), 0))


def fit(df: pd.DataFrame, biome: int, y: int, big: float) -> Fit:
    """The phase effects of every layer on P(a patch of `big` or more of the biome at height y), and the origin cut."""
    base_rows = df[df['weight'] > 1].drop_duplicates('seed')                 # one row a base seed: all seeds, sampled
    size = best_size(df)
    pos = df[(df['biome'] == biome) & (df['y'] == y) & (size >= big)].drop_duplicates('seed')
    neg = base_rows[~base_rows['seed'].isin(pos['seed'])]
    data = pd.concat([pos, neg]); label = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    weight = np.r_[np.ones(len(pos)), neg['weight'].to_numpy(dtype=float)]
    names = layer_columns(df)
    feats = []
    for n in names:
        pa, pb = data[n + '_pa'].to_numpy(), data[n + '_pb'].to_numpy()
        feats += [np.cos(2 * np.pi * pa) + np.cos(2 * np.pi * pb), np.sin(2 * np.pi * pa) + np.sin(2 * np.pi * pb)]
    X = np.column_stack(feats)
    b, se = _weighted_logistic(X, label, weight)
    out = Fit(biome, y, big, len(pos), len(neg))
    for i, n in enumerate(names):
        bc, bs = b[1 + 2 * i], b[2 + 2 * i]
        amp = math.hypot(bc, bs); centre = (math.atan2(bs, bc) / (2 * math.pi)) % 1.0
        out.layers.append(LayerFit(n, amp, centre, float(math.hypot(se[1 + 2 * i], se[2 + 2 * i]) / math.sqrt(2))))
    out.layers.sort(key=lambda l: -l.amplitude)
    # origin cuts: per layer, the side of the part the tail sits on and the threshold keeping 85% of it
    for n in names:
        v_pos, v_all = pos[n + '_v'].to_numpy(), base_rows[n + '_v'].to_numpy()
        if len(v_pos) < 30:
            continue
        med_pos, med_all = np.median(v_pos), np.median(v_all)
        if med_pos <= med_all:
            thr = float(np.quantile(v_pos, 0.85)); kept = float(np.mean(v_all <= thr)); out.parts[n] = ('<=', thr, kept)
        else:
            thr = float(np.quantile(v_pos, 0.15)); kept = float(np.mean(v_all >= thr)); out.parts[n] = ('>=', thr, kept)
    return out


def window_gain(a: float, h: float) -> float:
    """share of the large patches kept by a window of half-width h around a layer's centre (both stacks)"""
    t = np.linspace(-0.5, 0.5, 2001); f = np.exp(a * np.cos(2 * np.pi * t))
    return float((np.trapezoid(f * (np.abs(t) <= h), t) / np.trapezoid(f, t)) ** 2)


def choose_windows(layers: list[LayerFit], cost_gate: float = 1.0, cost_after: float = 300.0, min_amp: float = 0.15,
                   max_layers: int = 4, gpu_floor: float | None = None) -> list[tuple[LayerFit, float]]:
    """Half-widths that maximise (large patches kept) / (cost per seed), cost = cost_gate + share passed * cost_after
    (the work after the gate, in units of the gate's). gpu_floor: the gate runs on a card while the CPU does the rest,
    in parallel: seeds a second = min(card, CPU / share), so the value is kept / max(share, gpu_floor), gpu_floor the
    share at which the two are even (the CPU's rate on gated seeds over the card's gate rate)."""
    chosen = [l for l in layers if l.amplitude >= max(min_amp, 3 * l.se)][:max_layers]
    hs = [0.5] * len(chosen)
    if gpu_floor is not None:   # from the CPU model's windows (the descent is local)
        cpu = dict((id(l), h) for l, h in choose_windows(layers, cost_gate, cost_after, min_amp, max_layers))
        hs = [cpu.get(id(l), 0.5) for l in chosen]
    grid = [0.5, 0.4, 0.33, 0.28, 0.24, 0.2, 0.17, 0.14, 0.12, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03]
    def value(hv):
        keep = 1.0; share = 1.0
        for l, h in zip(chosen, hv):
            keep *= window_gain(l.amplitude, h); share *= (2 * h) ** 2
        if gpu_floor is not None:
            return keep / max(share, gpu_floor)
        return keep / (cost_gate + share * cost_after)
    for _ in range(4):   # coordinate descent over the grid
        for i in range(len(chosen)):
            best = max(grid, key=lambda h: value(hs[:i] + [h] + hs[i + 1:]))
            hs[i] = best
    return [(l, h) for l, h in zip(chosen, hs) if h < 0.5]


LEVELS = [('s64', 64), ('s32', 32), ('s16', 16), ('s8', 8), ('s4', 4)]   # the survey's lattice estimates (64 and 32 8-connected)


def flood_fracs(df: pd.DataFrame, biome: int, y: int, bar: float, aim: float = 0.8, q: float = 0.01, min_n: int = 30) -> dict | None:
    """Each lattice level's flood threshold as a fraction of the bar: the q-quantile of (the level's estimate / the exact
    count) over the survey's largest exactly measured patches (those of 0.5+ of the bar, or the largest 100 when there
    are fewer; the lower of that and the same over the largest 30: big patches are thinner), times aim. A patch of aim
    times the bar then passes each level with probability about 1 - q. None when there are fewer than min_n patches."""
    g = df[(df['biome'] == biome) & (df['y'] == y) & (df['exact'] > 0)].sort_values('exact', ascending=False)
    if len(g) < min_n:
        return None
    n_half = int((g['exact'] >= 0.5 * bar).sum())
    sets = [g.head(max(n_half, min(100, len(g)))), g.head(min_n)]
    return {step: aim * min(float(np.quantile(s[col] / s['exact'], q)) for s in sets) for col, step in LEVELS}


def profile_text(biome_key: str, world: str, y: int, fit: Fit, windows, record: float, cut_layer: str | None = None,
                 fracs: dict | None = None) -> str:
    """An origin profile from a fit: the windows, the strongest part cut, floods scaled to the record (fracs: the
    calibrated thresholds of flood_fracs; else fixed shares)."""
    lines = [f'# {biome_key} at (0, 0), {"large biomes" if world == "lb" else "default world type"}: generated by octavian.calibrate',
             f'# from a survey: {fit.n_big} seeds with a patch of {fit.big / 1e6:.3g}M+ against {fit.n_base} base seeds',
             f'target {biome_key}', f'world {world}', 'region origin', f'y {y}', 'seeds ap']
    for l, h in windows:
        lines.append(f'gate {l.channel} {l.octave} {l.centre:.3f} {h:.3f}   # amplitude {l.amplitude:.2f} +- {l.se:.2f}')
    if cut_layer and cut_layer in fit.parts:
        op, thr, kept = fit.parts[cut_layer]
        lines.append(f'cut {CHANNEL[cut_layer[0]]} {int(cut_layer[1:])} {op} {thr:.3f}   # keeps 85% of the tail and {kept:.3f} of the seeds')
    r = record / 1e6
    if fracs:   # calibrated: a 64-lattice first when it is selective enough to pay for itself
        if fracs[64] >= 0.1: lines.append(f'flood 64 conn8 {fracs[64] * r:.3g}   # keeps ~99% of patches of 0.8 of the record')
        lines += [f'flood 32 conn8 {fracs[32] * r:.3g}', f'flood 16 {fracs[16] * r:.3g}', f'flood 8 {fracs[8] * r:.3g}', f'flood 4 {fracs[4] * r:.3g}']
    else:
        lines += [f'flood 32 conn8 {0.12 * r:.3g}', f'flood 16 {0.3 * r:.3g}', f'flood 8 {0.55 * r:.3g}', f'flood 4 {0.78 * r:.3g}']
    lines += [f'candidate {0.95 * r:.3g}', f'window {max(1500, int(3 * math.sqrt(record / 16)))}']
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------------------------------------ anywhere profiles

@dataclass
class PartFit:
    """The climate where large patches sit: a logistic fit of 'a large patch here' on the low octaves' parts of the
    noise (both stacks summed, times the factor) at the patch against random points. Its linear predictor is the
    anywhere search's score: coarse terms on the broadest octave of each noise, fine terms on all of them."""
    terms: list            # (layer name, coefficient, z) by |z|
    n_big: int
    n_base: int


def fit_parts(df: pd.DataFrame, biome: int, y: int, big: float) -> PartFit:
    base_rows = df[df['weight'] > 1].drop_duplicates('seed')
    size = best_size(df)
    pos = df[(df['biome'] == biome) & (df['y'] == y) & (size >= big)].drop_duplicates('seed')
    neg = base_rows[~base_rows['seed'].isin(pos['seed'])]
    names = layer_columns(df)
    data = pd.concat([pos, neg]); label = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    weight = np.r_[np.ones(len(pos)), neg['weight'].to_numpy(dtype=float)]
    X = np.column_stack([data[n + '_v'].to_numpy(dtype=float) for n in names])
    b, se = _weighted_logistic(X, label, weight)
    terms = [(n, float(b[1 + i]), float(b[1 + i] / se[1 + i]) if se[1 + i] > 0 else 0.0) for i, n in enumerate(names)]
    terms.sort(key=lambda t: -abs(t[2]))
    return PartFit(terms, len(pos), len(neg))


def anywhere_profile_text(biome_key: str, world: str, y: int, phase: Fit, parts: PartFit, record: float, min_z: float = 4.0,
                          fracs: dict | None = None) -> str:
    """A bounded profile: a narrow gate from the phase fit (a gated world costs ~1e7 times a gate test), the coarse
    score on the broadest octave of each noise that matters, the fine score on every octave that matters, lattice
    floods sized to the record."""
    lines = [f'# {biome_key} anywhere inside the border, {"large biomes" if world == "lb" else "default world type"}: generated by octavian.calibrate',
             f'# from a survey at (0, 0): {parts.n_big} seeds with a large patch against {parts.n_base} base seeds',
             f'target {biome_key}', f'world {world}', 'region bounded', f'y {y}', 'seeds splitmix']
    for l, h in choose_windows(phase.layers, cost_after=1e7, max_layers=3):
        lines.append(f'gate {l.channel} {l.octave} {l.centre:.3f} {h:.3f}   # amplitude {l.amplitude:.2f} +- {l.se:.2f}')
    good = [(n, c, z) for n, c, z in parts.terms if abs(z) >= min_z]
    broadest = {}
    for n, c, z in good:
        ch = n[0]
        if ch not in broadest or int(n[1:]) < int(broadest[ch][0][1:]): broadest[ch] = (n, c, z)
    if not broadest and parts.terms: broadest[parts.terms[0][0][0]] = parts.terms[0]
    scale = 10.0 / max(abs(c) for _, c, _ in broadest.values())       # (the scale is free)
    for n, c, z in sorted(broadest.values(), key=lambda t: -abs(t[2])):
        lines.append(f'coarse {CHANNEL[n[0]]} {int(n[1:])} {c * scale:.3f}   # z {z:.0f}')
    lowest = min(int(n[1:]) for n, _, _ in broadest.values())
    period = 256 << (-lowest); r = max(16, period // 1024)
    lines.append(f'table {r} {max(8, r // 2)}')
    lines.append('scan 0.01 512 1024')
    for n, c, z in (good or parts.terms[:1]):
        lines.append(f'fine {CHANNEL[n[0]]} {int(n[1:])} {c * scale:.3f}')
    cells = record / 16
    step = 4
    while step < 64 and cells / (step * step) > 800: step *= 2          # the first lattice: a record-size patch is ~400+ samples
    lines += ['sites 64 2 96', 'probe 16 4']
    r6 = record / 1e6; frac = {64: 0.3, 32: 0.4, 16: 0.5, 8: 0.65, 4: 0.8}
    s = step
    if fracs:   # calibrated on the (0, 0) survey's exact patches (flood_fracs; the shapes are the biome's, wherever it is)
        frac = dict(fracs)
    while s >= 4:   # (the first, coarsest one 8-connected and lower: a coarse 4-connected lattice cuts thin necks)
        lines.append(f'flood {s} conn8 {(fracs[s] if fracs else 0.3) * r6:.3g}' if s == step else f'flood {s} {frac[s] * r6:.3g}'); s //= 2
    lines += [f'candidate {0.95 * r6:.3g}', f'window {max(1500, int(3 * math.sqrt(cells)))}']
    return '\n'.join(lines) + '\n'
