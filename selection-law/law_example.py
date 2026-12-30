"""The forecast of Algorithm 1 in 12 lines. python law_example.py"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr

def log2_count(u, v, t):
    """log2 of the number of draws N with E min_{i<=N} sum_j Y_j^2 <= t, Y_j ~ N(u_j, v_j)."""
    u2 = np.asarray(u, float) ** 2; v = np.asarray(v, float)
    if t >= (u2 + v).sum(): return 0.
    if t <= 0: return np.inf
    mean = lambda lb: (v / (1 + 2 * np.exp(lb) * v) + u2 / (1 + 2 * np.exp(lb) * v) ** 2).sum() - t
    lo, hi = -5., 5.
    while mean(lo) < 0: lo -= 5
    while mean(hi) > 0: hi += 5
    b = np.exp(brentq(mean, lo, hi, xtol=1e-12)); q = 1 + 2 * b * v
    I = .5 * np.log(q).sum() + b * (u2 / q).sum() - b * t
    lam = b * np.sqrt((2 * v ** 2 / q ** 2 + 4 * u2 * v / q ** 3).sum())
    ell = brentq(lambda x: x - 1 + np.exp(-x) - I, 0, I + 2)
    return max(ell, I - lam ** 2 / 2 - log_ndtr(-lam) - np.euler_gamma) / np.log(2)

if __name__ == '__main__':
    k = 12; p = 10 ** (-1.5 * np.linspace(0, 1, k)); p /= p.sum(); u = np.full(k, k ** -.5)
    law = log2_count(u, .66 * p, .5); r = np.random.default_rng(0)
    N = int(round(2 ** law)); m = np.mean([((u + np.sqrt(.66 * p) * r.standard_normal((N, k))) ** 2).sum(1).min() for _ in range(4000)])
    print(f'forecast 2^{law:.2f} = {N} draws; mean best cost of {N} draws: {m:.3f} (target 0.5)')
