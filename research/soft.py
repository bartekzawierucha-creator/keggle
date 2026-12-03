"""Soft-overlap global search in a fixed box S (jax autograd + L-BFGS).
mode: 'free' | 'c2' | 'c4' | 'mirror'; homotopy=True starts from disks and morphs to squares."""
import sys
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update('jax_enable_x64', True)
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import pool


def expand(z, S, mode, n):
    z = z.reshape(-1, 3)
    x, y, a = z[:, 0], z[:, 1], z[:, 2]
    if mode == 'c2':
        X = jnp.concatenate([x, S - x]); Y = jnp.concatenate([y, S - y]); A = jnp.concatenate([a, a])
    elif mode == 'mirror':
        X = jnp.concatenate([x, S - x]); Y = jnp.concatenate([y, y]); A = jnp.concatenate([a, -a])
    elif mode == 'c4':
        X = jnp.concatenate([x, S - y, S - x, y]); Y = jnp.concatenate([y, x, S - y, S - x])
        A = jnp.concatenate([a, a + jnp.pi / 2, a, a + jnp.pi / 2])
    else:
        X, Y, A = x, y, a
    if X.shape[0] < n:  # odd n with symmetry: centre square
        X = jnp.append(X, S / 2); Y = jnp.append(Y, S / 2); A = jnp.append(A, 0.0)
    return X, Y, A


def sq_energy(X, Y, A, S):
    n = X.shape[0]
    I, J = np.triu_indices(n, 1)
    dx, dy = X[J] - X[I], Y[J] - Y[I]
    a1, a2 = A[I], A[J]
    depth = jnp.full(dx.shape, 1e9)
    for ang in (a1, a1 + jnp.pi / 2, a2, a2 + jnp.pi / 2):
        h1 = 0.5 * (jnp.abs(jnp.cos(a1 - ang)) + jnp.abs(jnp.sin(a1 - ang)))
        h2 = 0.5 * (jnp.abs(jnp.cos(a2 - ang)) + jnp.abs(jnp.sin(a2 - ang)))
        depth = jnp.minimum(depth, h1 + h2 - jnp.abs(dx * jnp.cos(ang) + dy * jnp.sin(ang)))
    h = 0.5 * (jnp.abs(jnp.cos(A)) + jnp.abs(jnp.sin(A)))
    wall = jnp.maximum(h - X, 0) ** 2 + jnp.maximum(X + h - S, 0) ** 2 + jnp.maximum(h - Y, 0) ** 2 + jnp.maximum(Y + h - S, 0) ** 2
    return jnp.sum(jnp.maximum(depth, 0) ** 2) + jnp.sum(wall)


def disk_energy(X, Y, S):
    n = X.shape[0]
    I, J = np.triu_indices(n, 1)
    d = jnp.sqrt((X[J] - X[I]) ** 2 + (Y[J] - Y[I]) ** 2 + 1e-18)
    r = 0.5
    wall = jnp.maximum(r - X, 0) ** 2 + jnp.maximum(X + r - S, 0) ** 2 + jnp.maximum(r - Y, 0) ** 2 + jnp.maximum(Y + r - S, 0) ** 2
    return jnp.sum(jnp.maximum(2 * r - d, 0) ** 2) + jnp.sum(wall)


def search(n, S, mode='free', homotopy=False, restarts=20, seed=0):
    k = {'free': 1, 'c2': 2, 'mirror': 2, 'c4': 4}[mode]
    m = n // k
    rng = np.random.default_rng(seed)

    fsq = jax.jit(jax.value_and_grad(lambda z: sq_energy(*expand(z, S, mode, n), S)))
    fdk = jax.jit(jax.value_and_grad(lambda z: disk_energy(*expand(z, S, mode, n)[:2], S * 1.06)))
    best = None
    for r in range(restarts):
        z = np.column_stack([rng.uniform(0.5, S - 0.5, m), rng.uniform(0.5, S - 0.5, m), rng.uniform(0, np.pi / 2, m)]).ravel()
        if homotopy:  # disks in a slightly larger box spread squares evenly, then squares take over
            res = minimize(lambda v: [np.asarray(t) for t in fdk(v)], z, jac=True, method='L-BFGS-B', options={'maxiter': 3000})
            z = res.x
        res = minimize(lambda v: [np.asarray(t) for t in fsq(v)], z, jac=True, method='L-BFGS-B',
                       options={'maxiter': 20000, 'ftol': 1e-24, 'gtol': 1e-16})
        X, Y, A = expand(res.x, S, mode, n)
        p = np.column_stack([np.asarray(X), np.asarray(Y), np.asarray(A)])
        if best is None or res.fun < best[0]:
            best = (res.fun, p)
        if res.fun < 1e-22:
            return p, res.fun, r + 1
    return best[1], best[0], restarts
