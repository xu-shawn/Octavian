"""The statistics behind every report (docs/EVALUATION.md): Poisson rates, the exponential tail, a generalised Pareto
check of it, time to a size, and comparisons of two runs."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

Z95 = 1.959963984540054


def poisson_interval(k: int, conf: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) interval for the mean of a Poisson count k."""
    a = 1 - conf
    lo = 0.0 if k == 0 else stats.chi2.ppf(a / 2, 2 * k) / 2
    hi = stats.chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return float(lo), float(hi)


def rate_ratio(k1: int, t1: float, k2: int, t2: float, conf: float = 0.95) -> tuple[float, float, float]:
    """Ratio of two Poisson rates k1/t1 : k2/t2 with the exact interval from the binomial split of k1 + k2."""
    if k1 + k2 == 0:
        return float('nan'), 0.0, float('inf')
    a = 1 - conf
    n = k1 + k2
    p_lo = 0.0 if k1 == 0 else stats.beta.ppf(a / 2, k1, n - k1 + 1)
    p_hi = 1.0 if k1 == n else stats.beta.ppf(1 - a / 2, k1 + 1, n - k1)
    scale = t2 / t1
    f = lambda p: p / (1 - p) * scale if p < 1 else float('inf')
    ratio = (k1 / t1) / (k2 / t2) if k2 > 0 else float('inf')
    return ratio, f(p_lo), f(p_hi)


@dataclass
class Tail:
    """The tail above y0: n patches, e-fold L (mean excess) and its exact interval; the generalised Pareto shape xi
    and the p-value of the test that it is 0 (an exponential tail)."""
    y0: float
    n: int
    efold: float
    efold_lo: float
    efold_hi: float
    xi: float = float('nan')
    xi_p: float = float('nan')

    def survival(self, x: float) -> float:
        """P(size >= x | size >= y0) under the exponential fit."""
        return math.exp(-(x - self.y0) / self.efold)


def tail(sizes: np.ndarray, y0: float, conf: float = 0.95, pareto: bool = True) -> Tail:
    e = np.asarray(sizes, dtype=float)
    e = e[e >= y0] - y0
    n = len(e)
    if n == 0:
        return Tail(y0, 0, float('nan'), float('nan'), float('nan'))
    L = float(e.mean())
    a = 1 - conf
    lo = 2 * n * L / stats.chi2.ppf(1 - a / 2, 2 * n)
    hi = 2 * n * L / stats.chi2.ppf(a / 2, 2 * n)
    t = Tail(y0, n, L, float(lo), float(hi))
    if pareto and n >= 30 and L > 0:
        xi, _, sigma = stats.genpareto.fit(e / L, floc=0)
        ll_gpd = float(np.sum(stats.genpareto.logpdf(e / L, xi, 0, sigma)))
        ll_exp = float(np.sum(stats.expon.logpdf(e / L, 0, 1)))
        lr = max(0.0, 2 * (ll_gpd - ll_exp))
        t.xi, t.xi_p = float(xi), float(stats.chi2.sf(lr, 1))
    return t


@dataclass
class Forecast:
    x: float
    hours: float
    lo: float
    hi: float


def time_to(rate_y0: float, t: Tail, x: float) -> Forecast:
    """Expected hours to a patch of at least x: 1 / (r(y0) * exp(-(x - y0) / L)). The interval comes from the n
    patches above y0 (their count and their mean excess), on the log scale."""
    if t.n == 0 or rate_y0 <= 0:
        return Forecast(x, float('inf'), float('inf'), float('inf'))
    hours = 1 / (rate_y0 * t.survival(x))
    d = max(0.0, (x - t.y0) / t.efold)
    s = math.sqrt(1 / t.n + d * d / t.n)
    return Forecast(x, hours, hours * math.exp(-Z95 * s), hours * math.exp(Z95 * s))


def time_ratio(rate_a: float, ta: Tail, rate_b: float, tb: Tail, x: float) -> tuple[float, float, float, float, float]:
    """T_X(B) / T_X(A) (above 1: A is faster), split into the uniform term log(r_A/r_B) and the tail term
    (x - y0)(1/L_B - 1/L_A); with an interval on the log scale from both runs' counts."""
    fa, fb = time_to(rate_a, ta, x), time_to(rate_b, tb, x)
    ratio = fb.hours / fa.hours
    uniform = math.log(rate_a / rate_b)
    shape = (x - ta.y0) * (1 / tb.efold - 1 / ta.efold)
    da, db = (x - ta.y0) / ta.efold, (x - tb.y0) / tb.efold
    s = math.sqrt((1 + da * da) / ta.n + (1 + db * db) / tb.n)
    return ratio, ratio * math.exp(-Z95 * s), ratio * math.exp(Z95 * s), uniform, shape


def hms(hours: float) -> str:
    if not math.isfinite(hours):
        return 'never'
    if hours >= 48:
        return f'{hours / 24:.1f} d'
    if hours >= 1:
        return f'{hours:.1f} h'
    return f'{hours * 60:.0f} min'
