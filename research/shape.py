"""Bartek's idea: draw tilted blocks (r x c lattice at angle th) inside the S x S box, fill the rest with
upright lattice A (from bottom-left) and lattice B (shifted to top-right), count squares; maximise."""
import sys, math
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import pool


def block(r, c, th, x0, y0):
    """centres of an r x c tilted block; (x0,y0) = its lowest-left lattice corner."""
    u = np.array([math.cos(th), math.sin(th)]); v = np.array([-math.sin(th), math.cos(th)])
    I, J = np.meshgrid(np.arange(c) + 0.5, np.arange(r) + 0.5)
    P = np.array([x0, y0]) + I.ravel()[:, None] * u + J.ravel()[:, None] * v
    return np.column_stack([P, np.full(len(P), th)])


def poly_hits(cells, corners):
    """cells: (N,2) lower-left of upright unit cells; corners: (4,2) convex quad. True if interiors overlap (SAT)."""
    hit = np.ones(len(cells), bool)
    cell_c = np.stack([cells, cells + [1, 0], cells + [1, 1], cells + [0, 1]], 1)  # N,4,2
    axes = [np.array([1.0, 0]), np.array([0, 1.0])]
    for k in range(4):
        e = corners[(k + 1) % 4] - corners[k]; axes.append(np.array([-e[1], e[0]]) / np.hypot(*e))
    for ax in axes:
        a = cell_c @ ax; b = corners @ ax
        sep = (a.max(1) <= b.min() + 1e-12) | (b.max() <= a.min(1) + 1e-12)
        hit &= ~sep
    return hit


def count(S, blocks):
    """blocks: list of (r,c,th,x0,y0). returns (n, packing) or (0,None) if a block leaves the box/overlaps."""
    tilted = []; quads = []
    for r, c, th, x0, y0 in blocks:
        u = np.array([math.cos(th), math.sin(th)]); v = np.array([-math.sin(th), math.cos(th)])
        q = np.array([[x0, y0], [x0, y0] + c * u, [x0, y0] + c * u + r * v, [x0, y0] + r * v])
        if q.min() < -1e-12 or q.max() > S + 1e-12:
            return 0, None
        quads.append(q); tilted.append(block(r, c, th, x0, y0))
    K = int(math.floor(S + 1e-12)); f = S - K
    I, J = np.meshgrid(np.arange(K), np.arange(K)); I, J = I.ravel(), J.ravel()
    A = np.column_stack([I, J]).astype(float); B = A + f
    okA = np.ones(len(A), bool); okB = np.ones(len(B), bool)
    for q in quads:
        okA &= ~poly_hits(A, q); okB &= ~poly_hits(B, q)
    gA = okA.reshape(K, K).T  # [i][j]
    gB = okB.reshape(K, K).T
    cA = np.concatenate([np.zeros((K, 1), int), np.cumsum(gA, 1)], 1)          # A cells j<h
    cB = np.concatenate([np.cumsum(gB[:, ::-1], 1)[:, ::-1], np.zeros((K, 1), int)], 1)  # B cells j>=h
    val = cA + cB                                       # val[i][h], h=0..K
    dp = val[0].copy(); arg = [np.arange(K + 1)]
    for i in range(1, K):  # h_i <= h_{i-1}
        run = np.maximum.accumulate(dp[::-1])[::-1]      # best over h' >= h
        idx = np.array([h + np.argmax(dp[h:]) for h in range(K + 1)])
        arg.append(idx); dp = val[i] + run
    h = [int(np.argmax(dp))]
    for i in range(K - 1, 0, -1):
        h.append(int(arg[i][h[-1]]))
    h = h[::-1]
    up = []
    for i in range(K):
        for j in range(K):
            if j < h[i] and gA[i, j]: up.append((i + 0.5, j + 0.5))
            if j >= h[i] and gB[i, j]: up.append((i + f + 0.5, j + f + 0.5))
    up = np.array(up).reshape(-1, 2)
    P = np.vstack(tilted + [np.column_stack([up, np.zeros(len(up))])])
    return len(P), P
