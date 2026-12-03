"""Periodic band cell: tilted squares between lattice A (i+j <= -1-wA) and lattice B shifted (f,f) (i+j >= wB).
Period vector (P,-P). Surplus per period sigma = m/P - wA - wB. Find min f for which the cell is feasible."""
import sys
import numpy as np
from scipy.optimize import minimize

def pen(c1, a1, c2, a2):
    """SAT penetration depth (>0 overlap) for arrays of square pairs."""
    d = c2 - c1
    best = np.full(len(d), np.inf)
    for ang in (a1, a1 + np.pi / 2, a2, a2 + np.pi / 2):
        u = np.stack([np.cos(ang), np.sin(ang)], 1)
        h1 = 0.5 * (np.abs(np.cos(a1 - ang)) + np.abs(np.sin(a1 - ang)))
        h2 = 0.5 * (np.abs(np.cos(a2 - ang)) + np.abs(np.sin(a2 - ang)))
        best = np.minimum(best, h1 + h2 - np.abs((d * u).sum(1)))
    return best

class Cell:
    def __init__(s, P, wA, wB, m, f):
        s.P, s.m, s.f = P, m, f
        obs = []
        for i in range(-6, P + 7):
            for k in range(4):
                sa = -1 - wA - k; obs.append((i + 0.5, sa - i + 0.5))
                sb = wB + k; obs.append((i + f + 0.5, sb - i + f + 0.5))
        s.obs = np.array(obs)
        s.V = np.array([P, -P])
        I, J = np.triu_indices(m, 1)
        s.I, s.J = I, J
        s.mid = (1 - wA + wB + 2 * f) / 2  # channel centre line x+y=mid
        s.lo, s.hi = -wA - 2.0, wB + 2 * f + 2.0

    def energy(s, z):
        z = z.reshape(-1, 3); c, a = z[:, :2], z[:, 2]
        e = 0.0
        sm, df = c[:, 0] + c[:, 1], c[:, 0] - c[:, 1]
        e += (np.maximum(s.lo - sm, 0) ** 2 + np.maximum(sm - s.hi, 0) ** 2).sum()
        e += (np.maximum(-2 - df, 0) ** 2 + np.maximum(df - 2 * s.P - 2, 0) ** 2).sum()
        # tilted vs obstacles (only near ones)
        for k in range(s.m):
            dd = s.obs - c[k]
            near = (np.abs(dd).max(1) < 1.5)
            o = s.obs[near]
            if len(o):
                p = pen(np.repeat(c[k:k+1], len(o), 0), np.repeat(a[k], len(o)), o, np.zeros(len(o)))
                e += (np.maximum(p, 0) ** 2).sum()
        # tilted vs tilted incl. periodic images
        for sh in (np.zeros(2), s.V, -s.V):
            if not sh.any():
                if len(s.I):
                    p = pen(c[s.I], a[s.I], c[s.J] + sh, a[s.J]); e += (np.maximum(p, 0) ** 2).sum()
            else:
                ii, jj = np.meshgrid(np.arange(s.m), np.arange(s.m)); ii, jj = ii.ravel(), jj.ravel()
                p = pen(c[ii], a[ii], c[jj] + sh, a[jj]); e += (np.maximum(p, 0) ** 2).sum()
        return e

    def init(s, rng):
        t = (np.arange(s.m) + rng.uniform(-.2, .2, s.m)) * s.P / s.m
        off = rng.uniform(-.15, .15, s.m)
        x = t + s.mid / 2 + off; y = -t + s.mid / 2 + off
        a = rng.uniform(0, np.pi / 2, s.m)
        return np.column_stack([x, y, a]).ravel()

def feasible(P, wA, wB, m, f, tries, rng):
    cell = Cell(P, wA, wB, m, f)
    for _ in range(tries):
        z = cell.init(rng)
        r = minimize(cell.energy, z, method='L-BFGS-B', options={'maxiter': 3000, 'ftol': 1e-22, 'gtol': 1e-14})
        if r.fun < 1e-18:
            return r.x
    return None

def min_f(P, wA, wB, m, tries=12, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = 0.0, 0.999
    if feasible(P, wA, wB, m, hi, tries, rng) is None:
        return None
    for _ in range(14):
        mid = (lo + hi) / 2
        if feasible(P, wA, wB, m, mid, tries, rng) is not None:
            hi = mid
        else:
            lo = mid
    return hi

if __name__ == '__main__':
    P, wA, wB, m = map(int, sys.argv[1:5])
    f = min_f(P, wA, wB, m)
    print(P, wA, wB, m, 'sigma=%.3f' % (m / P - wA - wB), 'f=', f, 'band-rate f=%.3f' % (0.5 + (m / P - wA - wB) / 2))
