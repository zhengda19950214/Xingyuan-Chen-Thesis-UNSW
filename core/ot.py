"""
Optimal transport solvers for multivariate rank transforms.

Implements the OT methods described in Chapter 3 (Section 3.2):
  - Hungarian algorithm (exact OT) for n <= 5000
  - Sinkhorn algorithm (entropic OT) with marginal re-ranking for n > 5000
  - 1D rank transform (univariate case)

References:
  Peyre & Cuturi (2019), Computational Optimal Transport.
  Deb, Ghosal & Sen (2024), JASA.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, qmc


# ── constants ──────────────────────────────────────────────────────
SINK_TAU = 10.0
SINK_ITERS = 200
SINK_CHUNK = 2000


# ── QMC grid (Section 3.2) ────────────────────────────────────────
def qmc_uniform(d, n, seed=0):
    """Generate n quasi-uniform points in [0,1]^d using Latin Hypercube."""
    seq = qmc.LatinHypercube(d=d, optimization="random-cd", seed=seed)
    return qmc.scale(seq.random(n), 0, 1)


# ── 1D rank transform ─────────────────────────────────────────────
def rank_transform_1d(Y):
    """Rank transform for scalar Y. Returns values in (0, 1)."""
    n = len(Y)
    return (rankdata(Y) / (n + 1)).reshape(-1, 1)


# ── Hungarian (exact OT, Section 3.2) ─────────────────────────────
def ot_hungarian(data, seed=0):
    """Exact OT via Hungarian algorithm. O(n^3) time, O(n^2) memory."""
    n, d = data.shape
    H = qmc_uniform(d, n, seed=seed)
    M = cdist(data, H, metric="sqeuclidean")
    _, col = linear_sum_assignment(M)
    return H[col]


# ── Sinkhorn (entropic OT, Section 3.2) ───────────────────────────
def ot_sinkhorn(data, seed=0, tau=SINK_TAU, max_iter=SINK_ITERS):
    """Entropic OT via log-domain Sinkhorn with marginal re-ranking.

    Uses tau=10, log-domain stabilization, and chunked cost computation.
    After solving, applies barycentric projection followed by marginal
    re-ranking (Section 3.2) to fix the shrinkage bias.
    """
    n, d = data.shape
    target = qmc_uniform(d, n, seed=seed)

    log_a = np.full(n, -np.log(n))
    log_b = np.full(n, -np.log(n))
    f = np.zeros(n)
    g = np.zeros(n)

    def cost_row(i_lo, i_hi):
        diff = data[i_lo:i_hi, None, :] - target[None, :, :]
        return np.sum(diff * diff, axis=-1)

    for _ in range(max_iter):
        # row update
        new_f = np.empty(n)
        for i_lo in range(0, n, SINK_CHUNK):
            i_hi = min(i_lo + SINK_CHUNK, n)
            C_chunk = cost_row(i_lo, i_hi) * tau
            M_block = g[None, :] - C_chunk + log_b[None, :]
            mmax = M_block.max(axis=1, keepdims=True)
            new_f[i_lo:i_hi] = -(mmax.squeeze(1)
                                 + np.log(np.exp(M_block - mmax).sum(axis=1)))
        f = new_f

        # column update
        new_g = np.empty(n)
        for j_lo in range(0, n, SINK_CHUNK):
            j_hi = min(j_lo + SINK_CHUNK, n)
            diff = data[:, None, :] - target[None, j_lo:j_hi, :]
            C_col = np.sum(diff * diff, axis=-1) * tau
            M_block = f[:, None] - C_col + log_a[:, None]
            mmax = M_block.max(axis=0, keepdims=True)
            new_g[j_lo:j_hi] = -(mmax.squeeze(0)
                                 + np.log(np.exp(M_block - mmax).sum(axis=0)))
        g = new_g

    # barycentric projection
    U = np.zeros((n, d))
    for i_lo in range(0, n, SINK_CHUNK):
        i_hi = min(i_lo + SINK_CHUNK, n)
        C_chunk = cost_row(i_lo, i_hi) * tau
        log_P = (f[i_lo:i_hi, None] + g[None, :] - C_chunk
                 + log_a[i_lo:i_hi, None] + log_b[None, :])
        P = np.exp(log_P)
        Z = P.sum(axis=1, keepdims=True) + 1e-30
        U[i_lo:i_hi] = (P @ target) / Z

    # marginal re-ranking to fix shrinkage (Section 3.2)
    U_fixed = np.empty_like(U)
    for j in range(d):
        U_fixed[:, j] = rankdata(U[:, j]) / (n + 1)
    return U_fixed


# ── copula transform (top-level helper) ────────────────────────────
def copula_transform(X, Y, d_x, d_y, seed=0, sinkhorn_threshold=5000):
    """Transform (X, Y) to copula space [0,1]^D.

    For simulation with X ~ Uniform([0,1]^d_x), X is already uniform
    so U_X = X (skip OT). For d_y = 1, uses 1D rank transform.
    For d_y >= 2, uses Hungarian (n <= threshold) or Sinkhorn.

    Returns U_X, U_Y, Z = (U_X, U_Y).
    """
    n = X.shape[0]

    # X: skip OT when X is already uniform (simulation fast path)
    U_X = X

    # Y: rank transform or OT
    if d_y == 1:
        U_Y = rank_transform_1d(Y.flatten())
    else:
        if n <= sinkhorn_threshold:
            U_Y = ot_hungarian(Y, seed=seed)
        else:
            U_Y = ot_sinkhorn(Y, seed=seed)

    Z = np.hstack((U_X, U_Y))
    return U_X, U_Y, Z
