"""
Chapter 3, Figures 3.5--3.7: Ranked estimator validation.

Figure 3.5: Model A boxplot (MST, n=2000, 50 trials).
Figure 3.6: Hungarian vs Sinkhorn comparison (Model A, MST, n=2000, 50 trials).
Figure 3.7: Convergence curves (Models A, B, C, v=0.2, n in {500,1000,2000,5000}).

Model A: X ~ Beta(2,5) iid coords, Y = X1 + X2 + v*eps, d_x=2, d_y=1.
Model B: X ~ U[0,1]^2, Y = (X1+sin(X2)+v*eps1, cos(X1)+X2^2+v*eps2), d_x=2, d_y=2.
Model C: X ~ U[0,1]^2, Y = A*X + v*eps, A = [[1,.5],[.3,1]], d_x=d_y=2.

True eta^RANK computed by Monte Carlo (large-sample OT + kernel, 20 reps).

Output:
    results/ch3_boxplot_ModelA.png           (Figure 3.5)
    results/ch3_compare_ot_ModelA.png        (Figure 3.6)
    results/ch3_convergence_3models.png      (Figure 3.7)
    results/ch3_ranked_validation.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.deb_eta import eta_hat, estimate_sigma

# ── parameters ─────────────────────────────────────────────────
NOISE_LEVELS = [0.1, 0.2, 0.3]
N_TRIALS = 50
SEED = 42
N_BOXPLOT = 2000
N_LIST_CONV = [500, 1000, 2000, 5000]

# Sinkhorn settings (match core/ot.py)
SINK_TAU = 10.0
SINK_ITERS = 200
SINK_CHUNK = 2000

# ── OT helpers (imported for the Sinkhorn comparison) ──────────
from core.ot import ot_hungarian, ot_sinkhorn, rank_transform_1d, qmc_uniform

A_MAT = np.array([[1.0, 0.5], [0.3, 1.0]])


# ── model definitions ─────────────────────────────────────────
def sample_model_A(n, v, rng):
    """Model A: X ~ Beta(2,5), Y = X1 + X2 + v*eps."""
    X = rng.beta(2, 5, size=(n, 2))
    Y = (X[:, 0] + X[:, 1] + v * rng.standard_normal(n)).reshape(-1, 1)
    return X, Y

def sample_model_B(n, v, rng):
    """Model B: X ~ U[0,1]^2, Y = (X1+sin(X2), cos(X1)+X2^2) + v*eps."""
    X = rng.uniform(size=(n, 2))
    Y1 = X[:, 0] + np.sin(X[:, 1]) + v * rng.standard_normal(n)
    Y2 = np.cos(X[:, 0]) + X[:, 1] ** 2 + v * rng.standard_normal(n)
    return X, np.column_stack([Y1, Y2])

def sample_model_C(n, v, rng):
    """Model C: X ~ U[0,1]^2, Y = A*X + v*eps."""
    X = rng.uniform(size=(n, 2))
    Y = X @ A_MAT.T + v * rng.standard_normal((n, 2))
    return X, Y


# ── run one trial of Deb's ranked eta ─────────────────────────
def run_ranked_trial(sample_func, n, v, rep, ot_method="hungarian"):
    """Run eta^RANK with MST graph."""
    rng = np.random.default_rng(SEED + rep * 10000 + n + int(v * 1000))
    X, Y = sample_func(n, v, rng)
    d_x = X.shape[1]
    d_y = Y.shape[1]

    # rank X
    if d_x == 1:
        R_x = rank_transform_1d(X[:, 0])
    else:
        if ot_method == "hungarian":
            R_x = ot_hungarian(X, seed=SEED + rep)
        else:
            R_x = ot_sinkhorn(X, seed=SEED + rep)

    # rank Y
    if d_y == 1:
        R_y = rank_transform_1d(Y[:, 0])
    else:
        if ot_method == "hungarian":
            R_y = ot_hungarian(Y, seed=SEED + rep + 1)
        else:
            R_y = ot_sinkhorn(Y, seed=SEED + rep + 1)

    return eta_hat(R_x, R_y, neighbour_method="mst", skip_ot_x=True)


# ── compute true ranked eta by Monte Carlo ────────────────────
def compute_true_ranked_eta(sample_func, v, n_mc=10000, n_reps=20):
    vals = []
    for rep in range(n_reps):
        e = run_ranked_trial(sample_func, n_mc, v, rep + 9000,
                             ot_method="hungarian")
        vals.append(e)
    return float(np.mean(vals)), float(np.std(vals))


def main():
    os.makedirs("results", exist_ok=True)

    # ────────────────────────────────────────────────────────────
    # Compute true eta^RANK targets
    # ────────────────────────────────────────────────────────────
    print("Computing true eta^RANK targets ...", flush=True)
    true_A, true_B_model, true_C = {}, {}, {}
    for v in NOISE_LEVELS:
        mu, sd = compute_true_ranked_eta(sample_model_A, v)
        true_A[v] = mu
        print(f"  Model A v={v}: eta={mu:.4f} (sd={sd:.4f})", flush=True)

        mu, sd = compute_true_ranked_eta(sample_model_B, v)
        true_B_model[v] = mu
        print(f"  Model B v={v}: eta={mu:.4f} (sd={sd:.4f})", flush=True)

        mu, sd = compute_true_ranked_eta(sample_model_C, v)
        true_C[v] = mu
        print(f"  Model C v={v}: eta={mu:.4f} (sd={sd:.4f})", flush=True)

    # ────────────────────────────────────────────────────────────
    # Figure 3.5: Model A boxplot (MST, n=2000)
    # ────────────────────────────────────────────────────────────
    print("\nFigure 3.5: Model A boxplot ...", flush=True)
    rows_A = []
    for v in NOISE_LEVELS:
        vals = Parallel(n_jobs=-1)(
            delayed(run_ranked_trial)(sample_model_A, N_BOXPLOT, v, r)
            for r in range(N_TRIALS)
        )
        for r, val in enumerate(vals):
            rows_A.append({"v": v, "rep": r, "eta_hat": val})
        print(f"  v={v}: mean={np.mean(vals):.4f}", flush=True)

    df_A = pd.DataFrame(rows_A)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for j, v in enumerate(NOISE_LEVELS):
        ax = axes[j]
        data = df_A[df_A["v"] == v]["eta_hat"].values
        ax.boxplot([data], labels=["MST"], patch_artist=True,
                   boxprops=dict(facecolor="lightskyblue"))
        ax.axhline(true_A[v], ls="--", color="green", lw=1.2)
        ax.set_title(f"v = {v}")
        ax.set_ylabel(r"$\hat{\eta}^{\mathrm{RANK}}$")
    fig.suptitle("Model A, MST, n = 2000, 50 trials", fontsize=13)
    fig.tight_layout()
    fig.savefig("results/ch3_boxplot_ModelA.png", dpi=200)
    plt.close(fig)
    print("Saved Figure 3.5", flush=True)

    # ────────────────────────────────────────────────────────────
    # Figure 3.6: Hungarian vs Sinkhorn (Model A, n=2000)
    # ────────────────────────────────────────────────────────────
    print("\nFigure 3.6: Hungarian vs Sinkhorn ...", flush=True)
    rows_ot = []
    for v in NOISE_LEVELS:
        for ot_method in ["hungarian", "sinkhorn"]:
            vals = Parallel(n_jobs=-1)(
                delayed(run_ranked_trial)(
                    sample_model_A, N_BOXPLOT, v, r, ot_method)
                for r in range(N_TRIALS)
            )
            for r, val in enumerate(vals):
                rows_ot.append({"v": v, "ot": ot_method,
                                "rep": r, "eta_hat": val})
            print(f"  v={v} {ot_method}: mean={np.mean(vals):.4f}",
                  flush=True)

    df_ot = pd.DataFrame(rows_ot)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for j, v in enumerate(NOISE_LEVELS):
        ax = axes[j]
        d_h = df_ot[(df_ot["v"] == v) &
                    (df_ot["ot"] == "hungarian")]["eta_hat"].values
        d_s = df_ot[(df_ot["v"] == v) &
                    (df_ot["ot"] == "sinkhorn")]["eta_hat"].values
        bp = ax.boxplot([d_h, d_s], labels=["Hungarian", "Sinkhorn"],
                        patch_artist=True)
        bp["boxes"][0].set_facecolor("lightskyblue")
        bp["boxes"][1].set_facecolor("lightsalmon")
        ax.axhline(true_A[v], ls="--", color="green", lw=1.2)
        ax.set_title(f"v = {v}")
        ax.set_ylabel(r"$\hat{\eta}^{\mathrm{RANK}}$")
    fig.suptitle("Model A, MST, n = 2000, 50 paired trials", fontsize=13)
    fig.tight_layout()
    fig.savefig("results/ch3_compare_ot_ModelA.png", dpi=200)
    plt.close(fig)
    print("Saved Figure 3.6", flush=True)

    # ────────────────────────────────────────────────────────────
    # Figure 3.7: Convergence (Models A, B, C, v=0.2)
    # ────────────────────────────────────────────────────────────
    print("\nFigure 3.7: Convergence ...", flush=True)
    v_conv = 0.2
    model_specs = [
        ("Model A", sample_model_A, true_A[v_conv]),
        ("Model B", sample_model_B, true_B_model[v_conv]),
        ("Model C", sample_model_C, true_C[v_conv]),
    ]

    fig, ax = plt.subplots(figsize=(6, 5))
    rows_conv = []
    for mname, sfunc, true_eta in model_specs:
        mses = []
        for n in N_LIST_CONV:
            print(f"  {mname} n={n} ...", flush=True)
            vals = Parallel(n_jobs=-1)(
                delayed(run_ranked_trial)(sfunc, n, v_conv, r)
                for r in range(N_TRIALS)
            )
            mse = np.mean([(v - true_eta) ** 2 for v in vals])
            mses.append(mse)
            for r, val in enumerate(vals):
                rows_conv.append({"model": mname, "n": n, "v": v_conv,
                                  "rep": r, "eta_hat": val})
        ax.loglog(N_LIST_CONV, mses, "-o", label=mname)

    # reference slope -1
    ns = np.array(N_LIST_CONV, dtype=float)
    ref = mses[0] * (ns[0] / ns)
    ax.loglog(ns, ref, "--", color="grey", lw=1, label="slope -1")

    ax.set_xlabel("n")
    ax.set_ylabel("MSE")
    ax.set_title(f"Convergence, v = {v_conv}, MST, 50 trials")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/ch3_convergence_3models.png", dpi=200)
    plt.close(fig)
    print("Saved Figure 3.7", flush=True)

    # ── save CSV ───────────────────────────────────────────────
    df_conv = pd.DataFrame(rows_conv)
    df_all = pd.concat([df_A, df_ot, df_conv], ignore_index=True)
    df_all.to_csv("results/ch3_ranked_validation.csv", index=False)
    print("Saved results/ch3_ranked_validation.csv", flush=True)


if __name__ == "__main__":
    main()
