"""calibrate.fit and choose_windows on a synthetic survey with a known phase effect."""
import numpy as np
import pandas as pd

from octavian import calibrate


def synthetic(n=200000, amp=1.2, centre=0.5, base=50, seed=3):
    rng = np.random.default_rng(seed)
    pa, pb = rng.random(n), rng.random(n)
    other_a, other_b = rng.random(n), rng.random(n)
    logit = -6 + amp * (np.cos(2 * np.pi * (pa - centre)) + np.cos(2 * np.pi * (pb - centre)))
    big = rng.random(n) < 1 / (1 + np.exp(-logit))
    v = rng.normal(0, 0.3, n) - 0.4 * big                      # the part at the origin sits lower for the tail
    df = pd.DataFrame({'index': np.arange(n), 'seed': np.arange(n) + 1000, 'biome': 179, 'y': 256,
                       'weight': 1, 's64': np.where(big, 3e6, 1e5), 's32': 0, 's16': 0, 's8': 0, 's4': 0, 'exact': 0,
                       't-10_pa': pa, 't-10_pb': pb, 't-10_v': v, 'h-8_pa': other_a, 'h-8_pb': other_b, 'h-8_v': rng.normal(0, 0.3, n)})
    keep = big | (np.arange(n) % base == 0)
    df = df[keep].copy()
    df.loc[~big[keep], 'weight'] = base
    df.loc[big[keep] & (df['index'] % base == 0).to_numpy(), 'weight'] = base   # a big base seed: a base row too
    return df


def test_fit_recovers_effect_and_cut():
    df = synthetic()
    f = calibrate.fit(df, 179, 256, 1e6)
    t = next(l for l in f.layers if l.name == 't-10'); h = next(l for l in f.layers if l.name == 'h-8')
    assert abs(t.amplitude - 1.2) < 0.15 and abs(((t.centre - 0.5 + 0.5) % 1) - 0.5) < 0.03
    assert h.amplitude < 4 * h.se + 0.05
    op, thr, kept = f.parts['t-10']
    assert op == '<=' and kept < 0.9


def test_windows_narrow_for_strong_layers():
    strong = calibrate.LayerFit('t-10', 1.5, 0.5, 0.05); weak = calibrate.LayerFit('h-8', 0.3, 0.5, 0.05)
    w = dict((l.name, h) for l, h in calibrate.choose_windows([strong, weak]))
    assert 't-10' in w and w['t-10'] < w.get('h-8', 0.5)
    # a window keeps more of the tail than its share of seeds ((2h)^2), the more the stronger the layer
    assert abs(calibrate.window_gain(0.0, 0.25) - 0.25) < 1e-3
    assert 1 > calibrate.window_gain(1.5, 0.25) > calibrate.window_gain(0.5, 0.25) > 0.25
