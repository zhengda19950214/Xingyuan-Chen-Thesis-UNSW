"""
Compute true B and eta for all models used in the thesis.

This script uses Monte Carlo numerical integration (core/targets.py)
to produce the reference values in Tables 5.1 and 5.2.

Output:
    results/targets_D3.csv
    results/targets_D4.csv
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.targets import mc_true_B
from core.hellinger import eta_from_B

# ── D = 3 models (d_x = 2, d_y = 1) ──────────────────────────
def g_D3_M1(X): return (X[:, 0] + np.sin(X[:, 1])).reshape(-1, 1)
def g_D3_M2(X): return (X[:, 0] * X[:, 1]).reshape(-1, 1)
def g_D3_M3(X): return np.log(1.0 + X[:, 0] + X[:, 1]).reshape(-1, 1)
def g_D3_M4(X): return np.sin(np.pi * X[:, 0] * X[:, 1]).reshape(-1, 1)

D3_MODELS = {
    "M1-3D": g_D3_M1, "M2-3D": g_D3_M2,
    "M3-3D": g_D3_M3, "M4-3D": g_D3_M4,
}

# ── D = 4 models (d_x = 3, d_y = 1) ──────────────────────────
def g_D4_M1(X):
    return (0.5 * X[:, 0]
            + 0.5 * np.sin(np.pi * X[:, 1] * X[:, 2])).reshape(-1, 1)

def g_D4_M2(X):
    return (0.5 * (np.sin(np.pi * X[:, 0])
                   + np.sin(np.pi * X[:, 1])
                   + np.sin(np.pi * X[:, 2]))).reshape(-1, 1)

def g_D4_M3(X):
    return np.exp(-(X[:, 0] - X[:, 1]) ** 2
                  - (X[:, 2] - 0.5) ** 2).reshape(-1, 1)

def g_D4_M4(X):
    return np.log(1.0 + X[:, 0] + X[:, 1] * X[:, 2]).reshape(-1, 1)

D4_MODELS = {
    "M1-4D": g_D4_M1, "M2-4D": g_D4_M2,
    "M3-4D": g_D4_M3, "M4-4D": g_D4_M4,
}

NOISE_LEVELS = [0.1, 0.2, 0.3]


def compute_all(models, d_x, d_y, label):
    rows = []
    for mname, gfunc in models.items():
        for v in NOISE_LEVELS:
            print(f"  {mname}  v={v} ...", end=" ", flush=True)
            B, se = mc_true_B(gfunc, v, d_x, d_y,
                              N_out=200_000, N_in=50_000, seed=0)
            eta = eta_from_B(B)
            print(f"B={B:.5f}  eta={eta:.4f}  se={se:.6f}", flush=True)
            rows.append({"model": mname, "v": v, "B": B,
                         "eta": eta, "se_B": se})
    df = pd.DataFrame(rows)
    path = f"results/targets_{label}.csv"
    df.to_csv(path, index=False)
    print(f"Saved {path}", flush=True)
    return df


def main():
    os.makedirs("results", exist_ok=True)

    print("D = 3 targets:", flush=True)
    compute_all(D3_MODELS, d_x=2, d_y=1, label="D3")

    print("\nD = 4 targets:", flush=True)
    compute_all(D4_MODELS, d_x=3, d_y=1, label="D4")


if __name__ == "__main__":
    main()
