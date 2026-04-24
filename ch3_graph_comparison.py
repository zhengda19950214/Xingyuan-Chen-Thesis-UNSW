"""
Chapter 3, Figures 3.1--3.4: MSE analysis of graph methods for Deb's eta.

Uses the NON-RANKED estimator (raw Y, no OT on Y) with a Gaussian kernel.
Graph methods: MST and k-NN with k in {1, ..., 50}.
Sigma estimated as median pairwise distance (Euclidean) on raw Y.

Headline model (Figures 3.1--3.3):
    X ~ U[0,1]^2, Y = X1 + sin(X2) + v*eps, d_x=2, d_y=1.
    n in {2000, 5000}, 50 trials, v in {0, 0.1, 0.2, 0.3}.

Six extra models (Figure 3.4):
    (d_x=2, d_y=1): Y = X1*X2;  Y = sin(2*pi*X1) + X2^2.
    (d_x=2, d_y=2): Y = (X1+sin(X2), X2);  Y = A*X with A=[[1,.5],[.3,1]].
    (d_x=3, d_y=2): Y = (X1+X2, X2+X3);  Y = (sin(X1)+X2*X3, X1^2+X3).
    n = 5000, 50 trials.

True eta is computed from the closed-form derivation in Section 3.1.1.

Output:
    results/ch3_boxplot_3d_n5000.png        (Figure 3.1)
    results/ch3_mse_vs_noise.png            (Figure 3.2)
    results/ch3_k_sweep_3d_n5000.png        (Figure 3.3)
    results/ch3_k_sweep_grid_6models.png    (Figure 3.4)
    results/ch3_graph_comparison.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.deb_eta import (
    eta_hat, true_eta_gaussian, estimate_sigma_large,
)

# ── parameters ─────────────────────────────────────────────────
K_MAX = 50
N_TRIALS = 50
SEED = 42
NOISE_LEVELS_HEADLINE = [0.0, 0.1, 0.2, 0.3]
NOISE_LEVELS_PLOT = [0.1, 0.2, 0.3]   # for boxplot panels

# ── headline model ─────────────────────────────────────────────
def f_headline(X):
    return (X[:, 0] + np.sin(X[:, 1])).reshape(-1, 1)

# ── six extra models ───────────────────────────────────────────
def f_M2(X):
    return (X[:, 0] * X[:, 1]).reshape(-1, 1)

def f_M3(X):
    return (np.sin(2 * np.pi * X[:, 0]) + X[:, 1] ** 2).reshape(-1, 1)

def f_M4(X):
    return np.column_stack([X[:, 0] + np.sin(X[:, 1]), X[:, 1]])

def f_M5(X):
    A = np.array([[1.0, 0.5], [0.3, 1.0]])
    return X @ A.T

def f_M6(X):
    return np.column_stack([X[:, 0] + X[:, 1], X[:, 1] + X[:, 2]])

def f_M7(X):
    return np.column_stack([
        np.sin(X[:, 0]) + X[:, 1] * X[:, 2],
        X[:, 0] ** 2 + X[:, 2],
    ])

EXTRA_MODELS = {
    "M2 (X1*X2)":           (f_M2, 2, 1),
    "M3 (sin+sq)":          (f_M3, 2, 1),
    "M4 (X1+sin, X2)":      (f_M4, 2, 2),
    "M5 (AX)":              (f_M5, 2, 2),
    "M6 (X1+X2, X2+X3)":    (f_M6, 3, 2),
    "M7 (sin+prod, sq+X3)": (f_M7, 3, 2),
}


def run_trial(f_func, d_x, d_y, n, v, method, k, rep):
    """Run a single trial and return eta_hat."""
    rng = np.random.default_rng(SEED + rep * 10000 + n + int(v * 1000))
    X = rng.uniform(size=(n, d_x))
    fX = f_func(X)
    if fX.ndim == 1:
        fX = fX.reshape(-1, 1)
    Y = fX + v * rng.standard_normal((n, d_y))
    # Non-ranked estimator: use raw Y for the kernel (Section 3.1).
    return eta_hat(X, Y, neighbour_method=method, k=k,
                   seed=SEED + rep, skip_ot_x=True, rank_y=False)


def compute_true_eta(f_func, v, d_x, d_y):
    """Compute true eta via closed-form (Section 3.1.1)."""
    sigma = estimate_sigma_large(f_func, v, d_x, d_y, seed=1)
    return true_eta_gaussian(f_func, v, sigma, d_x, d_y)


def main():
    os.makedirs("results", exist_ok=True)

    # ────────────────────────────────────────────────────────────
    # Part 1: headline model, Figures 3.1--3.3
    # ────────────────────────────────────────────────────────────
    d_x, d_y = 2, 1
    print("Computing true eta for headline model ...", flush=True)
    true_etas = {}
    for v in NOISE_LEVELS_HEADLINE:
        if v == 0.0:
            true_etas[v] = 1.0
        else:
            true_etas[v] = compute_true_eta(f_headline, v, d_x, d_y)
        print(f"  v={v}: eta = {true_etas[v]:.6f}", flush=True)

    rows = []
    for n in [2000, 5000]:
        for v in NOISE_LEVELS_HEADLINE:
            print(f"Headline n={n} v={v} ...", flush=True)

            # MST
            mst_vals = Parallel(n_jobs=-1)(
                delayed(run_trial)(f_headline, d_x, d_y, n, v,
                                   "mst", 1, r)
                for r in range(N_TRIALS)
            )
            for r, val in enumerate(mst_vals):
                rows.append({"model": "headline", "n": n, "v": v,
                             "method": "mst", "k": 0,
                             "rep": r, "eta_hat": val})

            # k-NN for each k
            for k in range(1, K_MAX + 1):
                knn_vals = Parallel(n_jobs=-1)(
                    delayed(run_trial)(f_headline, d_x, d_y, n, v,
                                       "knn", k, r)
                    for r in range(N_TRIALS)
                )
                for r, val in enumerate(knn_vals):
                    rows.append({"model": "headline", "n": n, "v": v,
                                 "method": "knn", "k": k,
                                 "rep": r, "eta_hat": val})

    df_hl = pd.DataFrame(rows)

    # ── Figure 3.1: boxplot at n=5000 ─────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    show_k = [1, 3, 5, 8, 18]
    for j, v in enumerate(NOISE_LEVELS_PLOT):
        ax = axes[j]
        sub = df_hl[(df_hl["n"] == 5000) & (df_hl["v"] == v)]
        data = [sub[sub["method"] == "mst"]["eta_hat"].values]
        labels = ["MST"]
        for kk in show_k:
            data.append(sub[(sub["method"] == "knn") &
                            (sub["k"] == kk)]["eta_hat"].values)
            labels.append(f"k={kk}")
        bp = ax.boxplot(data, labels=labels, patch_artist=True)
        bp["boxes"][0].set_facecolor("lightpink")
        for p in bp["boxes"][1:]:
            p.set_facecolor("lightskyblue")
        ax.axhline(true_etas[v], ls="--", color="green", lw=1.2)
        ax.set_title(f"v = {v}")
        ax.set_ylabel(r"$\hat{\eta}$")
    fig.suptitle("Deb's eta, n = 5000, 50 trials", fontsize=13)
    fig.tight_layout()
    fig.savefig("results/ch3_boxplot_3d_n5000.png", dpi=200)
    plt.close(fig)
    print("Saved Figure 3.1", flush=True)

    # ── Figure 3.2: MSE vs noise ──────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for idx, n in enumerate([2000, 5000]):
        ax = axes[idx]
        for method_label, method, k in [("MST", "mst", 0),
                                        ("k=1", "knn", 1),
                                        ("k=3", "knn", 3),
                                        ("k=5", "knn", 5)]:
            mses = []
            for v in NOISE_LEVELS_PLOT:
                sub = df_hl[(df_hl["n"] == n) & (df_hl["v"] == v)]
                if method == "mst":
                    vals = sub[sub["method"] == "mst"]["eta_hat"].values
                else:
                    vals = sub[(sub["method"] == "knn") &
                               (sub["k"] == k)]["eta_hat"].values
                true = true_etas[v]
                mse = np.mean((vals - true) ** 2)
                mses.append(mse)
            style = "-o" if method == "mst" else "--s"
            color = "red" if method == "mst" else None
            ax.semilogy(NOISE_LEVELS_PLOT, mses, style, label=method_label,
                        color=color if method == "mst" else None)
        ax.set_xlabel("v")
        ax.set_ylabel("MSE")
        ax.set_title(f"n = {n}")
        ax.legend()
    fig.tight_layout()
    fig.savefig("results/ch3_mse_vs_noise.png", dpi=200)
    plt.close(fig)
    print("Saved Figure 3.2", flush=True)

    # ── Figure 3.3: k-sweep at n=5000 ─────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for j, v in enumerate(NOISE_LEVELS_PLOT):
        ax = axes[j]
        mse_k = []
        for k in range(1, K_MAX + 1):
            sub = df_hl[(df_hl["n"] == 5000) & (df_hl["v"] == v) &
                        (df_hl["method"] == "knn") & (df_hl["k"] == k)]
            vals = sub["eta_hat"].values
            mse_k.append(np.mean((vals - true_etas[v]) ** 2))
        ax.plot(range(1, K_MAX + 1), mse_k, "-", lw=1)
        mst_sub = df_hl[(df_hl["n"] == 5000) & (df_hl["v"] == v) &
                        (df_hl["method"] == "mst")]
        mst_mse = np.mean((mst_sub["eta_hat"].values - true_etas[v]) ** 2)
        ax.axhline(mst_mse, ls="--", color="red", lw=1.2, label="MST")
        ax.set_xlabel("k")
        ax.set_ylabel("MSE")
        ax.set_title(f"v = {v}")
        ax.legend()
    fig.suptitle("k-sweep, n = 5000, 50 trials", fontsize=13)
    fig.tight_layout()
    fig.savefig("results/ch3_k_sweep_3d_n5000.png", dpi=200)
    plt.close(fig)
    print("Saved Figure 3.3", flush=True)

    # ────────────────────────────────────────────────────────────
    # Part 2: six extra models, Figure 3.4
    # ────────────────────────────────────────────────────────────
    n_extra = 5000
    rows_extra = []
    true_extra = {}

    for mname, (ffunc, dx, dy) in EXTRA_MODELS.items():
        print(f"\n{mname} (d_x={dx}, d_y={dy})", flush=True)
        for v in NOISE_LEVELS_PLOT:
            true_eta = compute_true_eta(ffunc, v, dx, dy)
            true_extra[(mname, v)] = true_eta
            print(f"  v={v}: true eta = {true_eta:.6f}", flush=True)

            # MST
            mst_vals = Parallel(n_jobs=-1)(
                delayed(run_trial)(ffunc, dx, dy, n_extra, v,
                                   "mst", 1, r)
                for r in range(N_TRIALS)
            )
            for r, val in enumerate(mst_vals):
                rows_extra.append({"model": mname, "n": n_extra, "v": v,
                                   "method": "mst", "k": 0,
                                   "rep": r, "eta_hat": val})

            # k-NN sweep
            for k in range(1, K_MAX + 1):
                knn_vals = Parallel(n_jobs=-1)(
                    delayed(run_trial)(ffunc, dx, dy, n_extra, v,
                                       "knn", k, r)
                    for r in range(N_TRIALS)
                )
                for r, val in enumerate(knn_vals):
                    rows_extra.append({"model": mname, "n": n_extra, "v": v,
                                       "method": "knn", "k": k,
                                       "rep": r, "eta_hat": val})

    df_extra = pd.DataFrame(rows_extra)

    # ── Figure 3.4: 6-model k-sweep grid ──────────────────────
    model_names_extra = list(EXTRA_MODELS.keys())
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for idx, mname in enumerate(model_names_extra):
        ax = axes[idx // 3, idx % 3]
        for v in NOISE_LEVELS_PLOT:
            mse_k = []
            for k in range(1, K_MAX + 1):
                sub = df_extra[(df_extra["model"] == mname) &
                               (df_extra["v"] == v) &
                               (df_extra["method"] == "knn") &
                               (df_extra["k"] == k)]
                vals = sub["eta_hat"].values
                true = true_extra[(mname, v)]
                mse_k.append(np.mean((vals - true) ** 2))
            ax.plot(range(1, K_MAX + 1), mse_k, "-", lw=1, label=f"v={v}")
            mst_sub = df_extra[(df_extra["model"] == mname) &
                               (df_extra["v"] == v) &
                               (df_extra["method"] == "mst")]
            mst_mse = np.mean(
                (mst_sub["eta_hat"].values - true_extra[(mname, v)]) ** 2
            )
            ax.axhline(mst_mse, ls="--", lw=1)
        ax.set_xlabel("k")
        ax.set_ylabel("MSE")
        ax.set_title(mname, fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("k-sweep, n = 5000, 50 trials, 6 models", fontsize=13)
    fig.tight_layout()
    fig.savefig("results/ch3_k_sweep_grid_6models.png", dpi=200)
    plt.close(fig)
    print("Saved Figure 3.4", flush=True)

    # ── save all results ───────────────────────────────────────
    df_all = pd.concat([df_hl, df_extra], ignore_index=True)
    df_all.to_csv("results/ch3_graph_comparison.csv", index=False)
    print("Saved results/ch3_graph_comparison.csv", flush=True)


if __name__ == "__main__":
    main()
