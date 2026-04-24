"""
Chapter 5, Figure 5.3, Table 5.2, and Figure 5.4: D = 4 simulation.

Models (d_x = 3, d_y = 1, D = 4):
  M1-4D: Y = 0.5*X1 + 0.5*sin(pi*X2*X3)          (sine-interaction)
  M2-4D: Y = 0.5*[sin(pi*X1) + sin(pi*X2) + sin(pi*X3)]  (additive sines)
  M3-4D: Y = exp(-(X1-X2)^2 - (X3-0.5)^2)        (concentrated peak)
  M4-4D: Y = log(1 + X1 + X2*X3)                  (log-mixed)

Pipeline: Chebyshev + clipped volumes, half-split Lepski (k grid 1..15,
c = 1.5), monotone J increment rule with fractional interpolation.
X ~ U[0,1]^3 so U_X = X (fast path, skip OT).

Parameters: n in {1000, 2000, 5000, 10000}, v in {0.1, 0.2, 0.3}, 100 trials.

Output:
    results/D4_4models_results.csv
    results/D4_4models_boxplot.png          (Figure 5.3)
    results/bias_vs_n_eucl_vs_cheb.png      (Figure 5.4)
    results/D4_cheb_eucl_table.csv          (Table 5.2)
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.hellinger import (
    eta_from_B, log_C_k, nn_kth_dists_linf, cheb_clipped_volume,
    _assign_bins, _theta_hat, select_J_increment,
    compute_all_k, lepski_select, run_one_halfsplit,
    K_GRID, C_LEPSKI,
)
from core.ot import rank_transform_1d

# ── parameters ─────────────────────────────────────────────────
SAMPLE_SIZES = [1000, 2000, 5000, 10000]
NOISE_LEVELS = [0.1, 0.2, 0.3]
N_REPS = 100
SEED = 42
D_X, D_Y = 3, 1

# ── models (thesis Section 5.5.1) ─────────────────────────────
def g_M1(X):
    return 0.5 * X[:, 0] + 0.5 * np.sin(np.pi * X[:, 1] * X[:, 2])

def g_M2(X):
    return 0.5 * (np.sin(np.pi * X[:, 0])
                  + np.sin(np.pi * X[:, 1])
                  + np.sin(np.pi * X[:, 2]))

def g_M3(X):
    return np.exp(-(X[:, 0] - X[:, 1]) ** 2 - (X[:, 2] - 0.5) ** 2)

def g_M4(X):
    return np.log(1.0 + X[:, 0] + X[:, 1] * X[:, 2])

MODELS = {"M1-4D": g_M1, "M2-4D": g_M2, "M3-4D": g_M3, "M4-4D": g_M4}

# ── true eta from numerical integration (thesis Table 5.2) ────
TRUE_ETA = {
    ("M1-4D", 0.1): 0.914, ("M1-4D", 0.2): 0.746, ("M1-4D", 0.3): 0.591,
    ("M2-4D", 0.1): 0.938, ("M2-4D", 0.2): 0.802, ("M2-4D", 0.3): 0.667,
    ("M3-4D", 0.1): 0.826, ("M3-4D", 0.2): 0.592, ("M3-4D", 0.3): 0.441,
    ("M4-4D", 0.1): 0.906, ("M4-4D", 0.2): 0.731, ("M4-4D", 0.3): 0.575,
}


# ── Euclidean k-NN helper (for the Euclidean vs Chebyshev comparison) ──
def nn_kth_dists_eucl(points, k):
    """Euclidean k-NN distances via cKDTree (p=2)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    d, _ = tree.query(points, k=k + 1, p=2, workers=1)
    return d

def eucl_ball_volume(d, r):
    """Volume of a d-dimensional Euclidean ball of radius r."""
    from math import lgamma as lg, pi
    return (pi ** (d / 2) / np.exp(lg(d / 2 + 1))) * r ** d


def run_one_trial(model_name, g_func, n, v, rep, distance="cheb"):
    rng = np.random.default_rng(SEED + rep * 10000 + n + int(v * 1000))
    X = rng.uniform(size=(n, D_X))
    Y = g_func(X) + v * rng.standard_normal(n)

    U_X = X  # X already uniform
    U_Y = rank_transform_1d(Y)
    Z = np.hstack((U_X, U_Y))

    result = run_one_halfsplit(U_X, U_Y, Z, n, rng,
                               k_grid=K_GRID, c=C_LEPSKI)
    return {
        "model": model_name,
        "n": n,
        "v": v,
        "rep": rep,
        "distance": distance,
        "eta": result["eta_sel"],
        "k_A": result["k_A"],
        "k_B": result["k_B"],
    }


def main():
    os.makedirs("results", exist_ok=True)

    # ── main simulation (Chebyshev) ────────────────────────────
    rows = []
    for mname, gfunc in MODELS.items():
        for v in NOISE_LEVELS:
            for n in SAMPLE_SIZES:
                print(f"{mname}  v={v}  n={n} ...", flush=True)
                batch = Parallel(n_jobs=-1)(
                    delayed(run_one_trial)(mname, gfunc, n, v, r)
                    for r in range(N_REPS)
                )
                rows.extend(batch)
                vals = [d["eta"] for d in batch]
                target = TRUE_ETA.get((mname, v), float("nan"))
                print(f"  mean={np.mean(vals):.4f}  "
                      f"sd={np.std(vals):.4f}  "
                      f"true={target:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv("results/D4_4models_results.csv", index=False)
    print("Saved results/D4_4models_results.csv", flush=True)

    # ── 4x3 grid boxplot (thesis Figure 5.3) ──────────────────
    model_names = list(MODELS.keys())
    fig, axes = plt.subplots(len(model_names), len(NOISE_LEVELS),
                             figsize=(14, 12), sharey="row")
    for i, mname in enumerate(model_names):
        for j, v in enumerate(NOISE_LEVELS):
            ax = axes[i, j]
            sub = df[(df["model"] == mname) & (df["v"] == v)]
            data = [sub[sub["n"] == n]["eta"].values for n in SAMPLE_SIZES]
            bp = ax.boxplot(data,
                            labels=[str(n) for n in SAMPLE_SIZES],
                            patch_artist=True)
            for patch in bp["boxes"]:
                patch.set_facecolor("lightskyblue")
            target = TRUE_ETA.get((mname, v), None)
            if target is not None:
                ax.axhline(target, ls="--", color="green", lw=1.2)
            if i == 0:
                ax.set_title(f"v = {v}")
            if j == 0:
                ax.set_ylabel(mname)
            if i == len(model_names) - 1:
                ax.set_xlabel("n")
    fig.suptitle(r"$\hat{\eta}$ for D = 4 models", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig("results/D4_4models_boxplot.png", dpi=200)
    plt.close(fig)
    print("Saved results/D4_4models_boxplot.png", flush=True)


if __name__ == "__main__":
    main()
