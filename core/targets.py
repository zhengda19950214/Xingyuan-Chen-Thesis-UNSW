"""
Monte Carlo computation of true Bhattacharyya affinity B and Hellinger
correlation eta for the simulation DGPs.

Implements the numerical integration described in Chapter 5:
  B = E_f[ sqrt(f_Y(Y) / f_joint(X,Y)) ]
with X ~ U[0,1]^d_x, Y = g(X) + v*eps, eps ~ N(0, I_d_y).

References:
  Geenens & Lafaye de Micheaux (2022), Section 4.
"""
import numpy as np
from .hellinger import eta_from_B


def _log_phi_vec(E):
    """Log of product-normal density at each row of E (shape (*, d_y))."""
    d_y = E.shape[-1]
    sq = np.sum(E * E, axis=-1)
    return -0.5 * sq - 0.5 * d_y * np.log(2 * np.pi)


def mc_true_B(g_func, v, d_x, d_y,
              N_out=80_000, N_in=20_000, batch=500, seed=0):
    """Monte Carlo estimate of B = E_f[ sqrt(f_X * f_Y / f_joint) ].

    For DGP: X ~ U[0,1]^d_x, Y = g(X) + v*eps, eps ~ N(0, I_d_y).
    Since f_X = 1, this simplifies to B = E[ sqrt(f_Y(Y) / f_joint(X,Y)) ].

    Parameters
    ----------
    g_func : callable, X (n, d_x) -> (n, d_y) or (n,) for d_y=1
    v : noise level
    d_x, d_y : dimensions
    N_out : number of outer (joint) samples
    N_in : number of inner (proposal) samples for f_Y
    batch : batch size for log-sum-exp computation
    seed : random seed

    Returns
    -------
    B : float, estimated Bhattacharyya affinity
    se : float, standard error of the estimate
    """
    rng = np.random.default_rng(seed)

    # outer joint samples
    X = rng.random((N_out, d_x))
    eps = rng.standard_normal((N_out, d_y))
    gX = np.asarray(g_func(X)).reshape(N_out, d_y)
    Y = gX + v * eps

    # log f(X,Y) = log phi_d_y(eps) - d_y * log(v)
    log_f_joint = _log_phi_vec(eps) - d_y * np.log(v)

    # inner proposal for f_Y
    Xp = rng.random((N_in, d_x))
    gXp = np.asarray(g_func(Xp)).reshape(N_in, d_y)
    inv_v = 1.0 / v

    # compute log f_Y(Y_i) via log-sum-exp in batches
    log_fY = np.empty(N_out)
    log_norm = (-d_y * np.log(v) - np.log(N_in)
                - 0.5 * d_y * np.log(2 * np.pi))
    for s in range(0, N_out, batch):
        e = min(s + batch, N_out)
        diff = (Y[s:e, None, :] - gXp[None, :, :]) * inv_v
        sq = np.sum(diff * diff, axis=-1)
        m = sq.min(axis=1, keepdims=True)
        log_lse = (-0.5 * m.squeeze(1)
                   + np.log(np.exp(-0.5 * (sq - m)).sum(axis=1)))
        log_fY[s:e] = log_lse + log_norm

    # integrand = sqrt(f_Y / f_joint) = exp(0.5 * (log_fY - log_f_joint))
    log_int = 0.5 * (log_fY - log_f_joint)
    m = log_int.max()
    integ = np.exp(log_int - m)
    B = float(integ.mean() * np.exp(m))
    se = float(integ.std(ddof=1) / np.sqrt(N_out) * np.exp(m))
    return B, se


def compute_targets(g_func, d_x, d_y, noise_levels=(0.1, 0.2, 0.3),
                    N_out=80_000, N_in=20_000, seed=0):
    """Compute true B and eta for a model at each noise level.

    Returns dict: {v: (B, eta, se_B)}.
    """
    results = {}
    for v in noise_levels:
        s = seed + int(v * 1000)
        B, se = mc_true_B(g_func, v, d_x, d_y,
                          N_out=N_out, N_in=N_in, seed=s)
        eta = eta_from_B(B)
        results[v] = (B, eta, se)
    return results
