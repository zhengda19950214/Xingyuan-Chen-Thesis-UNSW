"""
Hellinger correlation estimator for random vectors.

Implements the full pipeline described in Chapter 4 of the thesis:
  - k-NN volume ratio estimator with Chebyshev distance and boundary clipping
  - Bias correction factor C_k from Gamma moments
  - Haar wavelet normalization with U-statistic denominator
  - Monotone increment rule for J selection with fractional interpolation
  - Half-split Lepski rule for k selection

References:
  Geenens & Lafaye de Micheaux (2022), JASA 117(538), 639-653.
"""
import numpy as np
from math import lgamma, exp
from scipy.spatial import cKDTree
from scipy.stats import rankdata


# ── constants ──────────────────────────────────────────────────────
K_GRID = list(range(1, 16))   # k = 1..15
C_LEPSKI = 1.5


# ── eta from B (eq. in Section 2.2) ───────────────────────────────
def eta_from_B(B):
    """Convert Bhattacharyya affinity B to Hellinger correlation eta."""
    t = float(np.clip(B, 1e-12, 1.0))
    inner = t ** 4 + np.sqrt(max(4.0 - 3.0 * t ** 4, 0.0))
    return float(np.clip(
        (2.0 / t ** 2) * np.sqrt(max(inner - 2.0, 0.0)), 0.0, 1.0))


# ── bias correction factor C_k (Section 4.1.1) ────────────────────
def log_C_k(k):
    """Log of C_k = Gamma(k)^3 / (Gamma(k+1/2) * Gamma(k-1/2)^2)."""
    return 3 * lgamma(k) - lgamma(k + 0.5) - 2 * lgamma(k - 0.5)


# ── Chebyshev k-NN distances (Section 4.1.3) ──────────────────────
def nn_kth_dists_linf(points, k):
    """Chebyshev (L_inf) k-NN distances via cKDTree.
    Returns (n, k+1) array: column 0 is self (0), column j is j-th NN."""
    tree = cKDTree(points)
    d, _ = tree.query(points, k=k + 1, p=np.inf, workers=1)
    return d


# ── boundary-clipped hypercube volume (Section 4.1.3) ─────────────
def cheb_clipped_volume(centers, r):
    """Volume of [u - r, u + r]^d intersected with [0, 1]^d."""
    upper = np.minimum(centers + r[:, None], 1.0)
    lower = np.maximum(centers - r[:, None], 0.0)
    side = np.clip(upper - lower, 0.0, None)
    return np.prod(side, axis=1)


# ── Haar bin assignment (Section 4.2) ──────────────────────────────
def _assign_bins(points, K):
    D = points.shape[1]
    idx = np.clip((points * K).astype(int), 0, K - 1)
    return (idx * (K ** np.arange(D))).sum(axis=1)


# ── U-statistic denominator theta_hat (Section 4.2.1) ─────────────
def _theta_hat(Z, W, J, n):
    D = Z.shape[1]
    K = 2 ** J
    flat_idx = _assign_bins(Z, K)
    S = np.zeros(K ** D)
    Q = np.zeros(K ** D)
    np.add.at(S, flat_idx, W)
    np.add.at(Q, flat_idx, W ** 2)
    return (K ** D) * (n / (n - 1)) * np.sum(S ** 2 - Q)


# ── monotone increment J selection (Section 4.3.2) ────────────────
def select_J_increment(Z, W, n):
    """Monotone increment rule with fractional interpolation at the cap.

    J_low = floor(log2(n) / D).  The monotone rule picks the largest
    J <= J_low where theta is still increasing.  When the rule hits the
    cap (J_peak == J_low), we interpolate between theta(J_low) and
    theta(J_low + 1) using the fractional part f = log2(n)/D - J_low.
    """
    D = Z.shape[1]
    J_cont = np.log2(max(n, 2)) / D
    J_low = max(1, int(np.floor(J_cont)))
    f = float(J_cont - J_low)

    thetas = {1: _theta_hat(Z, W, 1, n)}
    J_peak = 1
    for J in range(2, J_low + 1):
        thetas[J] = _theta_hat(Z, W, J, n)
        if thetas[J] > thetas[J - 1]:
            J_peak = J
        else:
            break

    theta_hard = thetas[J_peak]
    if J_peak == J_low:
        theta_high = _theta_hat(Z, W, J_low + 1, n)
        if theta_high >= theta_hard:
            theta_star = (1.0 - f) * theta_hard + f * theta_high
        else:
            theta_star = theta_hard
    else:
        theta_star = theta_hard
    return J_peak, theta_star


# ── compute B_norm for all k values ───────────────────────────────
def compute_all_k(U_X, U_Y, Z, n, k_grid=K_GRID):
    """Compute B_norm and sigma for each k in k_grid.

    Uses Chebyshev distance with boundary-clipped volumes.
    Returns (B_array, sigma_array) of length len(k_grid).
    """
    k_max = max(k_grid)
    d_x = U_X.shape[1]
    d_y = U_Y.shape[1]

    dZ = nn_kth_dists_linf(Z, k_max)
    dX = nn_kth_dists_linf(U_X, k_max)
    dY = nn_kth_dists_linf(U_Y, k_max)

    B_list, sig_list = [], []
    for k in k_grid:
        r_Z = np.maximum(dZ[:, k], 1e-15)
        r_X = np.maximum(dX[:, k], 1e-15)
        r_Y = np.maximum(dY[:, k], 1e-15)

        V_Z = np.maximum(cheb_clipped_volume(Z, r_Z), 1e-15)
        V_X = np.maximum(cheb_clipped_volume(U_X, r_X), 1e-15)
        V_Y = np.maximum(cheb_clipped_volume(U_Y, r_Y), 1e-15)

        C_k = exp(log_C_k(k))
        W = (C_k / (n * np.sqrt(max(n - 1, 1)))) * np.sqrt(V_Z / (V_X * V_Y))
        B_raw = float(np.sum(W))
        sigma_sq = float(np.sum(W ** 2) - B_raw ** 2 / n)
        sigma = np.sqrt(max(sigma_sq, 1e-30))

        _, theta_star = select_J_increment(Z, W, n)
        denom = np.sqrt(max(theta_star, 1e-30))
        B_norm = float(np.clip(B_raw / denom, 1e-12, 1.0))
        sig_norm = sigma / denom

        B_list.append(B_norm)
        sig_list.append(sig_norm)
    return np.array(B_list), np.array(sig_list)


# ── Lepski k selection (Section 4.4.1) ─────────────────────────────
def lepski_select(B_vals, sigma_vals, c=C_LEPSKI):
    """Standard Lepski rule: pick largest k such that B(k') - B(k) <= c*sigma(k')
    for all k' < k."""
    M = len(B_vals)
    k_star_idx = 0
    for j in range(1, M):
        ok = True
        for i in range(j):
            if B_vals[i] - B_vals[j] > c * sigma_vals[i]:
                ok = False
                break
        if ok:
            k_star_idx = j
        else:
            break
    return k_star_idx


# ── half-split Lepski (Section 4.4.2) ─────────────────────────────
def run_one_halfsplit(U_X, U_Y, Z, n, rng, k_grid=K_GRID, c=C_LEPSKI):
    """One realisation of the half-split Lepski estimator.

    Splits the sample into two halves, runs Lepski on each half,
    and averages the two eta estimates.

    Returns dict with eta_sel, k_A, k_B.
    """
    perm = rng.permutation(n)
    half = n // 2
    idxA, idxB = perm[:half], perm[half:2 * half]

    def _prep(idx):
        ux = U_X[idx]
        uy = U_Y[idx]
        z = np.hstack((ux, uy))
        return ux, uy, z, len(idx)

    U_Xa, U_Ya, Za, nA = _prep(idxA)
    U_Xb, U_Yb, Zb, nB = _prep(idxB)

    Ba, siga = compute_all_k(U_Xa, U_Ya, Za, nA, k_grid)
    Bb, sigb = compute_all_k(U_Xb, U_Yb, Zb, nB, k_grid)

    iA = lepski_select(Ba, siga, c)
    iB = lepski_select(Bb, sigb, c)

    eta_ab = eta_from_B(Bb[iA])
    eta_ba = eta_from_B(Ba[iB])

    return {
        "eta_sel": 0.5 * (eta_ab + eta_ba),
        "k_A": k_grid[iA],
        "k_B": k_grid[iB],
    }
