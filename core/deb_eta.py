"""
Deb's distribution-free dependence measure eta.

Implements the estimator described in Chapter 2 and Chapter 3:
  - Gaussian kernel
  - k-NN and MST graph construction
  - Ranked estimator via OT

References:
  Deb, Ghosal & Sen (2024), JASA.
"""
import numpy as np
from collections import defaultdict
from scipy.spatial.distance import pdist, cdist
from scipy.stats import qmc
from scipy.optimize import linear_sum_assignment
from sklearn.neighbors import kneighbors_graph


# ── kernel helpers ─────────────────────────────────────────────────
def gaussian_kernel_matrix(Y, sigma):
    """Gaussian kernel matrix K(i,j) = exp(-||Y_i - Y_j||^2 / (2*sigma^2))."""
    D2 = cdist(Y, Y, metric="sqeuclidean")
    return np.exp(-D2 / (2.0 * sigma ** 2))


def estimate_sigma(Y, n_pairs=200_000, seed=0):
    """Estimate kernel bandwidth as median pairwise Euclidean distance."""
    return float(np.median(pdist(Y, metric="euclidean")))


# ── MST (Prim's algorithm) ────────────────────────────────────────
def mst_from_points(X):
    """Compute MST edges via Prim's algorithm on Euclidean distances."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if n <= 1:
        return []
    in_mst = np.zeros(n, dtype=bool)
    key = np.full(n, np.inf)
    parent = np.full(n, -1, dtype=int)
    key[0] = 0.0
    for _ in range(n):
        u = int(np.argmin(np.where(in_mst, np.inf, key)))
        in_mst[u] = True
        mask = ~in_mst
        if not np.any(mask):
            break
        idx = np.where(mask)[0]
        d = np.linalg.norm(X[idx] - X[u], axis=1)
        improve = d < key[idx]
        key[idx[improve]] = d[improve]
        parent[idx[improve]] = u
    return [(int(parent[v]), int(v)) for v in range(n) if parent[v] != -1]


def neighbour_dict_mst(edges):
    """Build adjacency list from MST edges."""
    nb = defaultdict(list)
    for a, b in edges:
        if b not in nb[a]:
            nb[a].append(b)
        if a not in nb[b]:
            nb[b].append(a)
    return nb


# ── eta estimator (Section 2.1, eq. 2.3) ──────────────────────────
def eta_hat(X, Y, neighbour_method="mst", k=5, seed=0,
            skip_ot_x=False, rank_y=True):
    """Estimate Deb's eta from data (X, Y).

    Parameters
    ----------
    X : (n, d_x) array
    Y : (n, d_y) array
    neighbour_method : "mst" or "knn"
    k : neighbourhood size (only used for knn)
    seed : random seed for OT grid
    skip_ot_x : if True, skip OT on X (e.g., X is already uniform)
    rank_y : if True (default), rank-transform Y via OT before applying
             the kernel (ranked estimator eta^RANK).  If False, use raw Y
             for the kernel (non-ranked estimator eta_n, Chapter 3 Sec 3.1).

    Returns
    -------
    float : estimated eta
    """
    n, dim_x = X.shape
    dim_y = Y.shape[1]

    # rank transform X
    if skip_ot_x:
        R_x = X
    elif dim_x == 1:
        r = np.argsort(np.argsort(X[:, 0]))
        R_x = ((r + 1) / (n + 1))[:, None]
    else:
        seq = qmc.LatinHypercube(d=dim_x, optimization="random-cd", seed=seed)
        H_x = qmc.scale(seq.random(n), 0, 1)
        M_x = cdist(X, H_x, metric="sqeuclidean")
        _, col_x = linear_sum_assignment(M_x)
        R_x = H_x[col_x]

    # Y: rank-transform (ranked estimator) or use raw (non-ranked estimator)
    if rank_y:
        if dim_y == 1:
            r = np.argsort(np.argsort(Y[:, 0]))
            R_y = ((r + 1) / (n + 1))[:, None]
        else:
            seq = qmc.LatinHypercube(d=dim_y, optimization="random-cd",
                                     seed=seed + 1)
            H_y = qmc.scale(seq.random(n), 0, 1)
            M_y = cdist(Y, H_y, metric="sqeuclidean")
            _, col_y = linear_sum_assignment(M_y)
            R_y = H_y[col_y]
    else:
        R_y = Y

    # kernel on Y (ranked or raw)
    sigma = estimate_sigma(R_y)
    K = gaussian_kernel_matrix(R_y, sigma)

    # build graph on ranked X
    if neighbour_method == "mst":
        edges = mst_from_points(R_x)
        nb = neighbour_dict_mst(edges)
    else:
        G = kneighbors_graph(R_x, n_neighbors=k, mode="connectivity",
                             include_self=False)
        nb = defaultdict(list)
        rows, cols = G.nonzero()
        for a, b in zip(rows, cols):
            nb[int(a)].append(int(b))

    # compute eta (eq. 2.3)
    num = 0.0
    for i in range(n):
        if len(nb[i]) > 0:
            num += sum(K[i, j] for j in nb[i]) / len(nb[i])
    num /= n

    diag = np.trace(K) / n
    off = (K.sum() - np.trace(K)) / (n * (n - 1))

    return (num - off) / (diag - off)


# ── true eta via closed-form (Section 3.1.1) ──────────────────────
def true_eta_gaussian(f_func, tau, sigma, d_x, d_y=1,
                      N_mc=1_000_000, seed=0):
    """Compute true eta_K for the Gaussian kernel via Monte Carlo.

    DGP: X ~ U[0,1]^d_x, Y = f(X) + tau * eps, eps ~ N(0, I_d_y).

    Uses the closed-form derivation from Section 3.1.1:
      C = (sigma^2 / (sigma^2 + 2*tau^2))^(d_y/2)
      A = E[exp(-||f(X1)-f(X2)||^2 / (2*(sigma^2 + 2*tau^2)))]
      eta = (C - C*A) / (1 - C*A)
    """
    rng = np.random.default_rng(seed)
    X1 = rng.uniform(0.0, 1.0, size=(N_mc, d_x))
    X2 = rng.uniform(0.0, 1.0, size=(N_mc, d_x))

    f1 = np.atleast_2d(f_func(X1))
    f2 = np.atleast_2d(f_func(X2))
    if f1.shape[0] == 1 and f1.shape[1] == N_mc:
        f1 = f1.T
        f2 = f2.T

    delta_sq = np.sum((f1 - f2) ** 2, axis=1)
    A = np.exp(-delta_sq / (2 * (sigma ** 2 + 2 * tau ** 2))).mean()
    C = (sigma ** 2 / (sigma ** 2 + 2 * tau ** 2)) ** (d_y / 2)
    return (C - C * A) / (1 - C * A)


def estimate_sigma_large(f_func, tau, d_x, d_y=1,
                         n_big=500_000, seed=1):
    """Estimate kernel bandwidth sigma from a large sample."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n_big, d_x))
    fX = np.atleast_1d(f_func(X))
    if fX.ndim == 1:
        Y = fX + tau * rng.normal(size=n_big)
        idx1 = rng.integers(0, n_big, size=200_000)
        idx2 = rng.integers(0, n_big, size=200_000)
        d = np.abs(Y[idx1] - Y[idx2])
    else:
        Y = fX + tau * rng.normal(size=(n_big, d_y))
        idx1 = rng.integers(0, n_big, size=200_000)
        idx2 = rng.integers(0, n_big, size=200_000)
        d = np.linalg.norm(Y[idx1] - Y[idx2], axis=1)
    return float(np.median(d))
