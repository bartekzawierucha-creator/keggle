"""Best-known packing per n: load candidates, certify with the official metric, keep the best.

Store: data/best.csv.gz, columns n,square_id,x,y,angle as decimal strings (Kaggle format minus id).
"""
import csv
import gzip
import math
from pathlib import Path

import numpy as np

import metric

ROOT = Path(__file__).parent
BEST = ROOT / 'data' / 'best.csv.gz'
MAX_N = 1000


def side(p: np.ndarray) -> float:
    """Float bounding side L of packing p (rows: x, y, angle in radians)."""
    h = 0.5 * (np.abs(np.cos(p[:, 2])) + np.abs(np.sin(p[:, 2])))
    return float(max((p[:, 0] + h).max() - (p[:, 0] - h).min(), (p[:, 1] + h).max() - (p[:, 1] - h).min()))


def grid(n: int) -> np.ndarray:
    k = math.ceil(math.sqrt(n))
    return np.array([[i % k + 0.5, i // k + 0.5, 0.0] for i in range(n)])


def to_rows(p: np.ndarray) -> list[dict]:
    return [{'square_id': str(i), 'x': repr(float(x)), 'y': repr(float(y)), 'angle': repr(float(a))}
            for i, (x, y, a) in enumerate(p)]


def certify(p: np.ndarray, max_tries: int = 8) -> tuple[np.ndarray, float] | None:
    """Return (packing, certified L) accepted by the official metric; dilates centres on near-touch."""
    n = len(p)
    c = p[:, :2].mean(axis=0)
    for k in range(max_tries + 1):
        eps = 0.0 if k == 0 else 1e-13 * 4 ** k
        q = p.copy()
        q[:, :2] = c + (p[:, :2] - c) * (1 + eps)
        _, _, L, reason = metric.evaluate_single_puzzle(n, to_rows(q))
        if L is not None:
            return q, float(L)
        if 'float check' in reason and eps > 1e-7:
            return None
    return None


def load_best() -> dict[int, np.ndarray]:
    best = {n: grid(n) for n in range(1, MAX_N + 1)}
    if not BEST.exists():
        return best
    acc: dict[int, list] = {}
    with gzip.open(BEST, 'rt') as f:
        for r in csv.DictReader(f):
            acc.setdefault(int(r['n']), []).append((int(r['square_id']), float(r['x']), float(r['y']), float(r['angle'])))
    for n, rows in acc.items():
        best[n] = np.array([r[1:] for r in sorted(rows)])
    return best


def save_best(best: dict[int, np.ndarray]) -> None:
    BEST.parent.mkdir(exist_ok=True)
    with gzip.open(BEST, 'wt', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n', 'square_id', 'x', 'y', 'angle'])
        for n in sorted(best):
            for r in to_rows(best[n]):
                w.writerow([n, r['square_id'], r['x'], r['y'], r['angle']])


def offer(best: dict[int, np.ndarray], n: int, cand: np.ndarray, margin: float = 1e-12) -> bool:
    """Replace best[n] if cand is certified and strictly smaller; returns True on improvement."""
    if len(cand) != n or not np.isfinite(cand).all() or side(cand) >= side(best[n]) - margin:
        return False
    ok = certify(cand)
    if ok is None or ok[1] >= side(best[n]) - margin:
        return False
    best[n] = ok[0]
    return True


def total(best: dict[int, np.ndarray]) -> float:
    return sum(side(p) / math.sqrt(n) - 1 for n, p in best.items())


def write_submission(best: dict[int, np.ndarray], path: Path) -> None:
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
        i = 0
        for n in range(1, MAX_N + 1):
            for r in to_rows(best[n]):
                w.writerow([i, n, r['square_id'], r['x'], r['y'], r['angle']])
                i += 1
