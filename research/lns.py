"""Large-neighbourhood insert: free the squares in a disc of radius r, add one more, re-solve softly.
Success = packing of n+1 at side L_n (gain if L_n < L_{n+1})."""
import sys, time
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize
from scipy.spatial import cKDTree
jax.config.update('jax_enable_x64', True)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import pool, polish


def depth(x1, y1, a1, x2, y2, a2):
    dx, dy = x2 - x1, y2 - y1
    d = jnp.full(jnp.broadcast_shapes(dx.shape, a1.shape, a2.shape), 1e9)
    for ang in (a1, a1 + jnp.pi / 2, a2, a2 + jnp.pi / 2):
        h1 = 0.5 * (jnp.abs(jnp.cos(a1 - ang)) + jnp.abs(jnp.sin(a1 - ang)))
        h2 = 0.5 * (jnp.abs(jnp.cos(a2 - ang)) + jnp.abs(jnp.sin(a2 - ang)))
        d = jnp.minimum(d, h1 + h2 - jnp.abs(dx * jnp.cos(ang) + dy * jnp.sin(ang)))
    return d


def make_energy(fixed, k, L):
    fx, fy, fa = (jnp.asarray(fixed[:, i]) for i in range(3))
    I, J = np.triu_indices(k, 1)

    def e(z):
        z = z.reshape(-1, 3); x, y, a = z[:, 0], z[:, 1], z[:, 2]
        en = jnp.sum(jnp.maximum(depth(x[I], y[I], a[I], x[J], y[J], a[J]), 0) ** 2)
        if fixed.shape[0]:
            en += jnp.sum(jnp.maximum(depth(x[:, None], y[:, None], a[:, None], fx[None], fy[None], fa[None]), 0) ** 2)
        h = 0.5 * (jnp.abs(jnp.cos(a)) + jnp.abs(jnp.sin(a)))
        en += jnp.sum(jnp.maximum(h - x, 0) ** 2 + jnp.maximum(x + h - L, 0) ** 2 + jnp.maximum(h - y, 0) ** 2 + jnp.maximum(y + h - L, 0) ** 2)
        return en
    return jax.jit(jax.value_and_grad(e))


def attempt(p, L, c, r, rng):
    d = np.hypot(*(p[:, :2] - c).T)
    free = np.flatnonzero(d < r); ring = np.flatnonzero((d >= r) & (d < r + 1.6))
    k = len(free) + 1
    f = make_energy(p[ring], k, L)
    z = np.vstack([p[free], [c[0] + rng.normal(0, .2), c[1] + rng.normal(0, .2), rng.uniform(0, np.pi / 2)]])
    z[:, :2] += rng.normal(0, 0.05, (k, 2)); z[:, 2] += rng.normal(0, 0.1, k)
    res = minimize(lambda v: [np.asarray(t) for t in f(v)], z.ravel(), jac=True, method='L-BFGS-B',
                   options={'maxiter': 8000, 'ftol': 1e-28, 'gtol': 1e-18})
    if res.fun > 1e-24:
        return None
    keep = np.setdiff1d(np.arange(len(p)), free)
    return np.vstack([p[keep], res.x.reshape(-1, 3)])


def run(n, seconds, r=2.2, seed=0):
    best = pool.load_best(); rng = np.random.default_rng(seed)
    p = polish.normalize(best[n]); L = pool.side(p)
    target = pool.side(best[n + 1])
    t0, tries = time.time(), 0
    while time.time() - t0 < seconds:
        tries += 1
        c = p[rng.integers(len(p)), :2] + rng.normal(0, 0.5, 2)
        q = attempt(p, L, c, r, rng)
        if q is not None and polish.min_gap(q) > -1e-12:
            q = polish.polish(q, 10)
            if pool.offer(best, n + 1, q):
                pool.save_best(best)
                return n + 1, target, pool.side(best[n + 1]), tries
    return n + 1, target, None, tries


if __name__ == '__main__':
    sec = float(sys.argv[1])
    for n in map(int, sys.argv[2:]):
        print(run(n, sec), flush=True)
