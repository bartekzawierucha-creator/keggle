"""Import packings from external folders (npz/npy/csv) into the pool.  Usage: python harvest.py DIR..."""
import csv
import json
import gzip
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import pool


def _csv(path: Path, out: dict) -> None:
    opener = gzip.open if path.suffix == '.gz' else open
    acc = defaultdict(list)
    with opener(path, 'rt') as f:
        r = csv.DictReader(f)
        if not {'n', 'x', 'y', 'angle'} <= set(r.fieldnames or []):
            return
        for row in r:
            acc[int(row['n'])].append([float(row['x']), float(row['y']), float(row['angle'])])
    for n, rows in acc.items():
        out[n].append(np.array(rows))


def _arr(a: np.ndarray) -> np.ndarray | None:
    if a.ndim == 2 and a.shape[1] == 3:
        return a.astype(float)
    return None


def _npz(path: Path, out: dict) -> None:
    d = np.load(path, allow_pickle=False)
    m = re.search(r'n0*(\d+)', path.stem)
    if {'xy', 'th'} <= set(d.files) and m:
        out[int(m.group(1))].append(np.column_stack([d['xy'], d['th']]))
        return
    for k in d.files:
        mk = re.fullmatch(r'n0*(\d+)', k)
        a = _arr(d[k]) if mk else None
        if a is not None:
            out[int(mk.group(1))].append(a)


def _json(path: Path, out: dict) -> None:
    if path.stat().st_size > 300_000_000:
        return
    d = json.loads(path.read_text())
    if not isinstance(d, dict):
        return
    for k, v in d.items():
        sq = v.get('squares') if isinstance(v, dict) else v
        if str(k).isdigit() and isinstance(sq, list) and sq and isinstance(sq[0], list) and len(sq[0]) == 3:
            out[int(k)].append(np.array(sq, dtype=float))


def files(dirs: list[str]) -> list[Path]:
    out = []
    for d in dirs:
        for p in sorted(Path(d).rglob('*')):
            if '.git' not in p.parts and p.is_file() and (
                    p.name.endswith(('.csv', '.csv.gz', '.json', '.npz')) or re.fullmatch(r'n0*\d+\.npy', p.name)):
                out.append(p)
    return out


def collect(paths: list[Path]) -> dict[int, list[np.ndarray]]:
    out = defaultdict(list)
    for p in paths:
        try:
            if p.name.endswith(('.csv', '.csv.gz')):
                _csv(p, out)
            elif p.suffix == '.json':
                _json(p, out)
            elif p.suffix == '.npz':
                _npz(p, out)
            else:
                a = _arr(np.load(p, allow_pickle=False))
                if a is not None:
                    out[int(re.search(r'\d+', p.stem).group())].append(a)
        except (ValueError, OSError, KeyError, TypeError, AttributeError, UnicodeDecodeError):
            continue
    return out


def _variants(a: np.ndarray) -> list[np.ndarray]:
    deg = a.copy()
    deg[:, 2] = np.radians(a[:, 2])
    return [a, deg] if np.abs(a[:, 2]).max() > 1e-9 else [a]


def best_for(args) -> tuple[int, np.ndarray | None]:
    n, current, cands = args
    vs = sorted((v for c in cands if len(c) == n for v in _variants(c)), key=pool.side)
    ref = {n: current}
    for v in vs:
        if pool.side(v) >= pool.side(ref[n]) - 1e-12:
            break
        if pool.offer(ref, n, v):
            return n, ref[n]
    return n, None


def main(dirs: list[str]) -> None:
    best = pool.load_best()
    fs = files(dirs)
    small = [p for p in fs if p.stat().st_size < 2_000_000]
    batches = [small] + [[p] for p in fs if p.stat().st_size >= 2_000_000]
    with Pool() as pp:
        for batch in batches:
            cands = collect(batch)
            jobs = [(n, best[n], cands[n]) for n in sorted(cands) if 1 <= n <= pool.MAX_N]
            for n, p in pp.imap_unordered(best_for, jobs):
                if p is not None:
                    best[n] = p
            pool.save_best(best)
    print(f'total={pool.total(best):.10f}')


if __name__ == '__main__':
    main(sys.argv[1:])
