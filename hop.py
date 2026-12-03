"""Cross-n moves between neighbouring puzzles.

insert: a hole in packing(n) that fits one more square gives packing(n+1) with the same L.
drop:   packing(n+1) minus one boundary square, then LP polish, may beat packing(n).
Usage: python hop.py insert N1-N2 | python hop.py drop N1-N2 [seconds]
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

import polish
import pool


def _sq(x, y, a):
    return np.array([[x, y, a]])


def fits(p: np.ndarray, tree: cKDTree, s: np.ndarray, L: float) -> bool:
    x, y, a = s
    h = 0.5 * (abs(np.cos(a)) + abs(np.sin(a)))
    if x - h < -1e-12 or y - h < -1e-12 or x + h > L + 1e-12 or y + h > L + 1e-12:
        return False
    q = np.vstack([p, s])
    m = len(p)
    return all(polish._best_axis(q, i, m)[0] > 1e-12 for i in tree.query_ball_point(s[:2], polish.REACH + 1e-9))


def find_hole(p: np.ndarray, step: float = 0.02) -> np.ndarray | None:
    p = polish.normalize(p)
    L = pool.side(p)
    tree = cKDTree(p[:, :2])
    g = np.arange(0.5, L - 0.5 + 1e-12, step)
    pts = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    d, _ = tree.query(pts)
    angles = [0.0] + list(np.unique(np.round(p[:, 2] % (np.pi / 2), 6)))[:20]
    for pt in pts[d >= 1.0 - 1e-12]:
        for a in angles:
            s = np.array([pt[0], pt[1], a])
            if fits(p, tree, s, L):
                return np.vstack([p, s])
    return None


def boundary_ids(p: np.ndarray, tol: float = 1e-6) -> list[int]:
    h = 0.5 * (np.abs(np.cos(p[:, 2])) + np.abs(np.sin(p[:, 2])))
    lo, hi = p[:, :2] - h[:, None], p[:, :2] + h[:, None]
    L = pool.side(p)
    near = (lo < lo.min(axis=0) + tol) | (hi > lo.min(axis=0) + L - tol)
    return list(np.flatnonzero(near.any(axis=1)))


def run_insert(lo: int, hi: int) -> None:
    best = pool.load_best()
    for n in range(lo, min(hi, pool.MAX_N - 1) + 1):
        q = find_hole(best[n])
        if q is not None and pool.offer(best, n + 1, q):
            pool.save_best(best)
            print(f'insert n={n + 1} L={pool.side(best[n + 1]):.12f}', flush=True)
    print(f'total={pool.total(best):.10f}')


def run_drop(lo: int, hi: int, budget: float) -> None:
    best = pool.load_best()
    rng = np.random.default_rng(0)
    for n in range(max(lo, 1), min(hi, pool.MAX_N - 1) + 1):
        src = polish.normalize(best[n + 1])
        ids = boundary_ids(src)
        for j in rng.permutation(ids)[:8]:
            q = polish.polish(np.delete(src, j, axis=0), budget)
            if pool.offer(best, n, q):
                pool.save_best(best)
                print(f'drop n={n} L={pool.side(best[n]):.12f}', flush=True)
                break
    print(f'total={pool.total(best):.10f}')


if __name__ == '__main__':
    mode, span = sys.argv[1], sys.argv[2]
    a, b = map(int, span.split('-'))
    if mode == 'insert':
        run_insert(a, b)
    else:
        run_drop(a, b, float(sys.argv[3]) if len(sys.argv) > 3 else 5.0)
