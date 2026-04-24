# Hellinger Correlation for Random Vectors

Code to reproduce all simulation results in the thesis:

> **Distribution-free measure of association of random vectors via optimal transport**
> Xingyuan Chen, UNSW Sydney, 2025.

## Setup

```
pip install -r requirements.txt
```

## Repository structure

```
core/               shared modules (import these, do not run directly)
  hellinger.py      Hellinger correlation estimator (k-NN volumes, Haar normalization)
  ot.py             optimal transport solvers (Hungarian, Sinkhorn, rank transform)
  deb_eta.py        Deb's eta estimator (Gaussian kernel, MST/k-NN graphs)
  targets.py        Monte Carlo computation of true B and eta

ch3_graph_comparison.py     Chapter 3: MSE analysis of graph methods
ch3_ranked_validation.py    Chapter 3: ranked estimator validation
ch5_independence.py         Chapter 5: independence check
ch5_D3_simulation.py        Chapter 5: D=3 four-model simulation
ch5_D4_simulation.py        Chapter 5: D=4 four-model simulation
compute_targets.py          compute true B and eta for all models
```

## Which script produces which figure

| Figure | Script | Description |
|--------|--------|-------------|
| 3.1 | `ch3_graph_comparison.py` | Boxplot of Deb's eta, n=5000, MST vs k-NN |
| 3.2 | `ch3_graph_comparison.py` | MSE vs noise level, n=2000 and n=5000 |
| 3.3 | `ch3_graph_comparison.py` | k-sweep MSE, n=5000, headline model |
| 3.4 | `ch3_graph_comparison.py` | k-sweep MSE, n=5000, six extra models |
| 3.5 | `ch3_ranked_validation.py` | Model A boxplot, ranked eta, MST, n=2000 |
| 3.6 | `ch3_ranked_validation.py` | Hungarian vs Sinkhorn, Model A |
| 3.7 | `ch3_ranked_validation.py` | Convergence curves, Models A/B/C |
| 5.1 | `ch5_independence.py` | Independence check boxplot, D=3 |
| 5.2 | `ch5_D3_simulation.py` | D=3 four-model boxplot |
| 5.3 | `ch5_D4_simulation.py` | D=4 four-model boxplot |
| Table 5.1 | `ch5_D3_simulation.py` | D=3 targets (also `compute_targets.py`) |
| Table 5.2 | `ch5_D4_simulation.py` | D=4 targets (also `compute_targets.py`) |

## Running

Each script writes its output to a `results/` folder in the repo root. Run from the repo directory:

```
python ch5_independence.py
python ch5_D3_simulation.py
python ch5_D4_simulation.py
python ch3_graph_comparison.py
python ch3_ranked_validation.py
```

The Chapter 5 scripts take 10--60 minutes each depending on sample size and number of CPU cores. The Chapter 3 graph comparison script is the slowest because it sweeps k from 1 to 50 across many models.

## Key parameters

All parameters match the thesis:

- Chebyshev (L-infinity) distance with boundary-clipped hypercube volumes
- Half-split Lepski rule: k grid = {1, ..., 15}, slack constant c = 1.5
- Monotone increment rule for J with fractional interpolation at the cap
- Bias correction factor C_k = Gamma(k)^3 / (Gamma(k+1/2) * Gamma(k-1/2)^2)
- OT: Hungarian for n <= 5000, Sinkhorn (tau=10) with marginal re-ranking for n > 5000
- Deb's eta: Gaussian kernel, sigma = median pairwise distance
