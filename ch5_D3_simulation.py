"""
Chapter 5, Figure 5.2 and Table 5.1: D = 3 four-model boxplot.

Models (d_x = 2, d_y = 1, D = 3):
  M1-3D: Y = X1 + sin(X2)           (thesis Table 5.1)
  M2-3D: Y = X1 * X2
  M3-3D: Y = log(1 + X1 + X2)
  M4-3D: Y = sin(pi * X1 * X2)

Pipeline: Chebyshev + clipped volumes, half-split Lepski (k grid 1..15,
c = 1.5), monotone J increment rule with fractional interpolation.
X ~ U[0,1]^2 so U_X = X (fast path, skip OT).

Parameters: n in {1000, 2000, 5000}, v in {0.1, 0.2, 0.3}, 100 trials.

Output:
    results/D3_4models_results.csv
    results/D3_4models_boxplot.png
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.hellinger import (
    eta_from_B, compute_all_k, lepski_select, run_one_halfsplit,
    K_GRID, C_LEPSKI,
)
from core.ot import rank_transform_1d

# ── parameters ─────────────────────────────────────────────────
SAMPLE_SIZES = [1000, 2000, 5000]
NOISE_LEVELS = [0.1, 0.2, 0.3]
N_REPS = 100
SEED = 42
D_X, D_Y = 2, 1

# ── models (thesis Table 5.1) ─────────────────────────────────
def g_M1(X):
    return X[:, 0] + np.sin(X[:, 1])

def g_M2(X):
    return X[:, 0] * X[:, 1]

def g_M3(X):
    return np.log(1.0 + X[:, 0] + X[:, 1])

def g_M4(X):
    return np.sin(np.pi * X[:, 0] * X[:, 1])

MODELS = {"M1-3D": g_M1, "M2-3D": g_M2, "M3-3D": g_M3, "M4-3D": g_M4}

# ── true eta from numerical integration (thesis Table 5.1) ────
TRUE_ETA = {
    ("M1-3D", 0.1): 0.968, ("M1-3D", 0.2): 0.887, ("M1-3D", 0.3): 0.788,
    ("M2-3D", 0.1): 0.901, ("M2-3D", 0.2): 0.734, ("M2-3D", 0.3): 0.599,
    ("M3-3D", 0.1): 0.908, ("M3-3D", 0.2): 0.735, ("M3-3D", 0.3): 0.577,
    ("M4-3D", 0.1): 0.957, ("M4-3D", 0.2): 0.867, ("M4-3D", 0.3): 0.756,
}


def run_one_trial(model_name, g_func, n, v, rep):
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
        "eta": result["eta_sel"],
        "k_A": result["k_A"],
        "k_B": result["k_B"],
    }


def main():
    os.makedirs("results", exist_ok=True)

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
    df.to_csv("results/D3_4models_results.csv", index=False)
    print("Saved results/D3_4models_results.csv", flush=True)

    # ── 4x3 grid boxplot (thesis Figure 5.2) ──────────────────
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
    fig.suptitle(r"$\hat{\eta}$ for D = 3 models", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig("results/D3_4models_boxplot.png", dpi=200)
    plt.close(fig)
    print("Saved results/D3_4models_boxplot.png", flush=True)


if __name__ == "__main__":
    main()
