# Results

Experimental results, one folder per stage of the study. Figures are shared across the paper, this repo, and the research site.

| Folder | Stage |
|---|---|
| `00-foundation/` | Basis checks, gradient checks, function fitting |
| `01-exact-symmetries/` | Exact symmetries and the Hessian null space |
| `02-approximate-symmetries/` | Grid-induced symmetry breaking and small Hessian eigenvalues |
| `03-symbolic-extraction/` | Formula differences across seeds |

Each folder has:
- `figures/` — plots used in the paper or on the site
- `raw/` — the numbers behind them (e.g. `.csv`, `.json`), with the seed and configuration that produced them

## Index

| Figure | Description | Script |
|---|---|---|
| `00-foundation/figures/exp1_basis_k1.png`, `exp1_basis_k3.png` | B-spline basis, k = 1 and 3 | `exp1_basis_and_gradcheck.py` |
| `00-foundation/figures/exp2_fitted_curves.png`, `exp2_test_rmse_vs_G.png` | 1D least-squares and gradient-descent fits | `exp2_1d_fitting.py` |
| `00-foundation/figures/stepC_test_rmse_vs_G.png`, `stepC_train_curves.png` | Toy example on a fixed grid, 10 seeds | `analyze_stepC_D.py` |
| `00-foundation/figures/stepD_grid_extension_curves.png` | Least-squares refit ablation on a fixed core interval (not a reproduction of the grid extension of Liu et al.) | `analyze_stepC_D.py` |
| `00-foundation/figures/hidden_outside_full_vs_test_rmse.png` | Fraction of hidden values outside the full support vs test RMSE | `plot_hidden_partition.py` |
| `00-foundation/figures/hidden_partition_init_vs_final.png` | Hidden-value regions at initialization and at the end of training | `plot_hidden_partition.py` |

Keep filenames descriptive and stable (e.g. `hessian-spectrum-grid-sweep.png`), since the paper and site reference them by path.
