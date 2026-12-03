"""Contact-LP polisher: sequential linear programs that shrink L while keeping every square separated.

Usage: python polish.py N1-N2 [seconds_per_n]
Each pair keeps its currently best separating axis; |sin|,|cos| kinks are split into both one-sided
linearizations so axis-aligned squares cannot rotate into overlap unnoticed.
"""
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

import pool

KINK = 0.05
REACH = np.sqrt(2.0)


def _abs_terms(z: float, dz: np.ndarray) -> list[np.ndarray]:
    """Linear upper bounds of |z + dz·Δ|: one if z is far from 0, both signs near the kink."""
    if abs(z) > KINK:
        return [np.sign(z) * np.append(dz, z)]
    return [np.append(dz, z), -np.append(dz, z)]


def _gap_rows(p, i, j, a, s):
    """Rows (coef over (xi,yi,ti,xj,yj,tj), const) whose every combo keeps the gap on axis a of square i ≥ 0."""
    phi = p[i, 2] + a
    u = np.array([np.cos(phi), np.sin(phi)])
    v = np.array([-np.sin(phi), np.cos(phi)])
    d = p[j, :2] - p[i, :2]
    psi = p[j, 2] - phi
    base = np.array([-s * u[0], -s * u[1], s * d @ v, s * u[0], s * u[1], 0.0, s * d @ u - 0.5])
    # 0.5|cos psi| and 0.5|sin psi|, psi depends on tj (+1) and ti (-1)
    dc = 0.5 * np.array([0, 0, np.sin(psi), 0, 0, -np.sin(psi)])
    ds = 0.5 * np.array([0, 0, -np.cos(psi), 0, 0, np.cos(psi)])
    rows = []
    for tc in _abs_terms(0.5 * np.cos(psi), dc):
        for ts in _abs_terms(0.5 * np.sin(psi), ds):
            rows.append(base - tc - ts)
    return rows


def _best_axis(p, i, j):
    best = None
    for owner, other in ((i, j), (j, i)):
        for a in (0.0, np.pi / 2):
            phi = p[owner, 2] + a
            u = np.array([np.cos(phi), np.sin(phi)])
            proj = (p[other, :2] - p[owner, :2]) @ u
            s = 1.0 if proj >= 0 else -1.0
            psi = p[other, 2] - phi
            g = abs(proj) - 0.5 - 0.5 * (abs(np.cos(psi)) + abs(np.sin(psi)))
            if best is None or g > best[0]:
                best = (g, owner, other, a, s)
    return best


def min_gap(p: np.ndarray) -> float:
    pairs = cKDTree(p[:, :2]).query_pairs(REACH + 1e-9, output_type='ndarray')
    return min((_best_axis(p, i, j)[0] for i, j in pairs), default=1.0)


def _lp_step(p, t):
    n = len(p)
    nv = 3 * n + 1
    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def add(idx, coef):
        nonlocal r
        # constraint: coef[:-1]·Δ + coef[-1] >= 0  ->  -coef·Δ <= coef[-1]
        for k, c in zip(idx, coef[:-1]):
            if c:
                rows.append(r); cols.append(k); vals.append(-c)
        rhs.append(coef[-1]); r += 1

    for i, j in cKDTree(p[:, :2]).query_pairs(REACH + 4 * t, output_type='ndarray'):
        _, o, q, a, s = _best_axis(p, i, j)
        idx = [3 * o, 3 * o + 1, 3 * o + 2, 3 * q, 3 * q + 1, 3 * q + 2]
        for row in _gap_rows(p, o, q, a, s):
            add(idx, row)
    L = pool.side(p)
    for i in range(n):
        th = p[i, 2]
        for axis in (0, 1):
            for tc in _abs_terms(0.5 * np.cos(th), np.array([0.5 * -np.sin(th)])):
                for ts in _abs_terms(0.5 * np.sin(th), np.array([0.5 * np.cos(th)])):
                    h = tc + ts  # upper bound of half-extent: [dθ coef, const]
                    add([3 * i + axis, 3 * i + 2], np.array([1.0, -h[0], p[i, axis] - h[1]]))
                    add([3 * i + axis, 3 * i + 2, 3 * n], np.array([-1.0, -h[0], 1.0, L - p[i, axis] - h[1]]))
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    c = np.zeros(nv); c[-1] = 1.0
    bounds = [(-t, t)] * (3 * n) + [(-1.0, 0.0)]
    res = linprog(c, A_ub=A, b_ub=np.array(rhs), bounds=bounds, method='highs')
    if res.status != 0:
        return None
    return p + res.x[:-1].reshape(n, 3)


def normalize(p: np.ndarray) -> np.ndarray:
    h = 0.5 * (np.abs(np.cos(p[:, 2])) + np.abs(np.sin(p[:, 2])))
    q = p.copy()
    q[:, 0] -= (p[:, 0] - h).min()
    q[:, 1] -= (p[:, 1] - h).min()
    return q


def polish(p: np.ndarray, budget: float = 60.0, t: float = 0.02) -> np.ndarray:
    p = normalize(p)
    best, t0 = p, time.time()
    while t > 1e-9 and time.time() - t0 < budget:
        q = _lp_step(best, t)
        if q is None:
            t /= 2
            continue
        q = normalize(q)
        if min_gap(q) < -1e-13 or pool.side(q) > pool.side(best) - 1e-13:
            t /= 2
            continue
        best = q
    return best


def main(span: str, budget: float) -> None:
    lo, hi = map(int, span.split('-'))
    best = pool.load_best()
    gain = 0.0
    for n in range(lo, hi + 1):
        before = pool.side(best[n])
        if not np.abs(best[n][:, 2]).any():
            continue
        if pool.offer(best, n, polish(best[n], budget)):
            gain += (before - pool.side(best[n])) / np.sqrt(n)
            pool.save_best(best)
            print(f'n={n} {before:.12f} -> {pool.side(best[n]):.12f}', flush=True)
    print(f'gain={gain:.10f} total={pool.total(best):.10f}')


if __name__ == '__main__':
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 60.0)
