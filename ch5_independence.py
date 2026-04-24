"""
Chapter 5, Figure 5.1: Independence check.

DGP: X ~ U[0,1]^2, Y = eps (independent of X), eps ~ N(0,1).
     d_x = 2, d_y = 1, D = 3.  True eta = 0, true B = 1.

Pipeline: Chebyshev + clipped volumes, half-split Lepski (k grid 1..15,
c = 1.5), monotone J increment rule with fractional interpolation.

Output:
    results/independence_check_results.csv
    results/independence_check_boxplot.png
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

# ── parameters (match thesis Section 5.2) ─────────────────────
SAMPLE_SIZES = [1000, 2000, 5000]
N_REPS = 100
SEED = 42
D_X, D_Y = 2, 1


def run_one_trial(n, rep):
    """One independence trial: X ~ U[0,1]^2, Y ~ N(0,1)."""
    rng = np.random.default_rng(SEED + rep * 10000 + n)
    X = rng.uniform(size=(n, D_X))
    Y = rng.standard_normal(n)

    U_X = X  # X already uniform
    U_Y = rank_transform_1d(Y)
    Z = np.hstack((U_X, U_Y))

    result = run_one_halfsplit(U_X, U_Y, Z, n, rng,
                               k_grid=K_GRID, c=C_LEPSKI)
    return {
        "n": n,
        "rep": rep,
        "eta": result["eta_sel"],
        "k_A": result["k_A"],
        "k_B": result["k_B"],
    }


def main():
    os.makedirs("results", exist_ok=True)

    rows = []
    for n in SAMPLE_SIZES:
        print(f"n = {n} ...", flush=True)
        batch = Parallel(n_jobs=-1)(
            delayed(run_one_trial)(n, r) for r in range(N_REPS)
        )
        rows.extend(batch)
        vals = [d["eta"] for d in batch]
        print(f"  mean eta = {np.mean(vals):.4f}, "
              f"sd = {np.std(vals):.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv("results/independence_check_results.csv", index=False)
    print("Saved results/independence_check_results.csv", flush=True)

    # ── boxplot (thesis Figure 5.1) ────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    data = [df[df["n"] == n]["eta"].values for n in SAMPLE_SIZES]
    bp = ax.boxplot(data, labels=[str(n) for n in SAMPLE_SIZES],
                    patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("lightskyblue")
    ax.axhline(0.0, ls="--", color="green", lw=1.2, label="true eta = 0")
    ax.set_xlabel("n")
    ax.set_ylabel(r"$\hat{\eta}$")
    ax.set_title("Independence check (D = 3)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/independence_check_boxplot.png", dpi=200)
    plt.close(fig)
    print("Saved results/independence_check_boxplot.png", flush=True)


if __name__ == "__main__":
    main()
