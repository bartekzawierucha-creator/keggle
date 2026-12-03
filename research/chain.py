"""Force-chain kicks: perturb only squares on wall-to-wall contact paths, re-separate softly, LP-polish."""
import sys, time
import numpy as np
import jax
from collections import deque
from scipy.optimize import minimize
from scipy.spatial import cKDTree
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import pool, polish, soft


def chain_ids(p, tol=1e-7):
    p = polish.normalize(p); L = pool.side(p)
    h = 0.5 * (np.abs(np.cos(p[:, 2])) + np.abs(np.sin(p[:, 2])))
    adj = {i: [] for i in range(len(p))}
    for i, j in cKDTree(p[:, :2]).query_pairs(polish.REACH + 1e-9):
        if polish._best_axis(p, i, j)[0] < tol:
            adj[i].append(j); adj[j].append(i)
    out = set()
    for ax in (0, 1):
        lo = [i for i in adj if p[i, ax] - h[i] < tol]
        hi = set(i for i in adj if p[i, ax] + h[i] > L - tol)
        prev = {i: None for i in lo}; dq = deque(lo); end = None
        while dq:
            u = dq.popleft()
            if u in hi: end = u; break
            for v in adj[u]:
                if v not in prev: prev[v] = u; dq.append(v)
        while end is not None:
            out.add(end); end = prev[end]
    return sorted(out), p


def kick(p, ids, rng, amp=0.15):
    q = p.copy()
    sel = rng.choice(ids, size=min(len(ids), rng.integers(1, 4)), replace=False)
    near = cKDTree(q[:, :2]).query_ball_point(q[sel, :2], 1.6)
    grp = sorted(set(sel) | {j for g in near for j in g})
    q[grp, :2] += rng.normal(0, amp / 3, (len(grp), 2))
    q[sel, 2] += rng.normal(0, amp, len(sel))
    return q


def resolve(q, S):
    n = len(q)
    f = jax.jit(jax.value_and_grad(lambda z: soft.sq_energy(*soft.expand(z, S, 'free', n), S)))
    r = minimize(lambda v: [np.asarray(t) for t in f(v)], q.ravel(), jac=True, method='L-BFGS-B',
                 options={'maxiter': 5000, 'ftol': 1e-26, 'gtol': 1e-16})
    return r.x.reshape(-1, 3), r.fun


def run(n, seconds, seed=0):
    best = pool.load_best(); rng = np.random.default_rng(seed)
    ids, p = chain_ids(best[n]); L0 = pool.side(p); t0 = time.time(); tries = 0
    while time.time() - t0 < seconds:
        tries += 1
        q, e = resolve(kick(p, ids, rng), L0 * (1 + 2e-4))
        if e > 1e-24:
            continue
        q = polish.polish(q, 20)
        if polish.min_gap(q) > -1e-12 and pool.side(q) < L0 - 1e-10:
            return n, L0, pool.side(q), tries, q
    return n, L0, None, tries, None


if __name__ == '__main__':
    for n in map(int, sys.argv[2:]):
        r = run(n, float(sys.argv[1]))
        print(r[:4], flush=True)
