"""Experiment II: one-dimensional function fitting.

Setting (decided 2026-10-21): single edge, w_b = 0, w_s = 1, only the spline coefficients c
are trained; fixed uniform knots on [0, 1]; spline degree k = 3; G in {4, 8, 16}.

Data:
  train : 128 uniformly spaced points on [0, 1] (endpoints included)
  val   : 128 independent U[0, 1] points (data seed DATA_SEED, fixed)
  test  : 1001 fixed points linspace(0, 1, 1001); never used for any selection
Targets: f1 = x^2, f2 = sin(2 pi x), f3 = sin(10 pi x).

Methods
  LS : deterministic least squares reference, solved two ways and compared
       (QR of the design matrix A, and SVD via torch.linalg.lstsq driver 'gelsd').
       The normal equations are NOT used.
  GD : hand-written full-batch gradient descent with the analytic gradient of
       Derivation I, Prop. 1: grad = (2 w_s / N) A^T (A c - y). Initial c ~ N(0, 0.1^2),
       seeds 0, 1, 2 (3 seeds per configuration). Step size 1 / lambda_max(H),
       H = (2 / N) A^T A (Derivation I, Prop. 2); with this step size each step does not
       increase the loss of a quadratic. Fixed number of steps NUM_STEPS, no early stopping.

Recorded per run: train / val / test RMSE, max abs error on the test grid, parameter count,
training time, and for GD the distance to the LS solution. Also rank(A) and cond(A).

Run from the repository root:
    python code/experiments/00-foundation/exp2_1d_fitting.py
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "src"))
from bspline import bspline_basis, extend_grid  # noqa: E402

OUT = ROOT / "results" / "00-foundation"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
(OUT / "raw").mkdir(parents=True, exist_ok=True)

DTYPE = torch.float64
K = 3
GS = [4, 8, 16]
GD_SEEDS = [0, 1, 2]
DATA_SEED = 1234
NUM_STEPS = 20000
LO, HI = 0.0, 1.0

TARGETS = {
    "x^2": lambda x: x ** 2,
    "sin(2 pi x)": lambda x: torch.sin(2 * torch.pi * x),
    "sin(10 pi x)": lambda x: torch.sin(10 * torch.pi * x),
}

x_train = torch.linspace(LO, HI, 128, dtype=DTYPE)
x_val = torch.rand(128, generator=torch.Generator().manual_seed(DATA_SEED), dtype=DTYPE) * (HI - LO) + LO
x_test = torch.linspace(LO, HI, 1001, dtype=DTYPE)


def rmse(pred, y):
    return torch.sqrt(((pred - y) ** 2).mean()).item()


def metrics(c, A_tr, A_va, A_te, y_tr, y_va, y_te):
    return {
        "train_rmse": rmse(A_tr @ c, y_tr),
        "val_rmse": rmse(A_va @ c, y_va),
        "test_rmse": rmse(A_te @ c, y_te),
        "test_max_abs_err": (A_te @ c - y_te).abs().max().item(),
    }


def least_squares(A, y):
    t0 = time.perf_counter()
    Q, R = torch.linalg.qr(A)                                   # reduced QR
    c_qr = torch.linalg.solve_triangular(R, (Q.T @ y).unsqueeze(1), upper=True).squeeze(1)
    t_qr = time.perf_counter() - t0
    c_svd = torch.linalg.lstsq(A, y.unsqueeze(1), driver="gelsd").solution.squeeze(1)
    return c_qr, c_svd, t_qr


def gradient_descent(A, y, c0, lr, num_steps):
    N = A.shape[0]
    c = c0.clone()
    t0 = time.perf_counter()
    for _ in range(num_steps):
        grad = 2.0 / N * (A.T @ (A @ c - y))                    # Derivation I, Prop. 1 with w_s = 1
        c = c - lr * grad
    return c, time.perf_counter() - t0


# warm-up: the first call to the linear-algebra backend includes one-off setup time,
# which would otherwise be attributed to the first LS run
_A = torch.randn(8, 4, dtype=DTYPE)
torch.linalg.qr(_A); torch.linalg.lstsq(_A, torch.randn(8, 1, dtype=DTYPE), driver="gelsd")

runs, design = [], []
curves = {}
for G in GS:
    t = extend_grid(G, K, LO, HI, DTYPE)
    A_tr, A_va, A_te = (bspline_basis(x, t, K) for x in (x_train, x_val, x_test))
    N, M = A_tr.shape
    H = 2.0 / N * (A_tr.T @ A_tr)
    eig = torch.linalg.eigvalsh(H)
    lr = 1.0 / eig[-1].item()
    design.append({
        "G": G, "k": K, "num_params": M, "rank_A": int(torch.linalg.matrix_rank(A_tr)),
        "cond_A": torch.linalg.cond(A_tr).item(),
        "zero_columns": int((A_tr.abs().sum(0) == 0).sum()),
        "lambda_min_H": eig[0].item(), "lambda_max_H": eig[-1].item(), "lr": lr,
        "predicted_contraction_per_step": 1 - eig[0].item() / eig[-1].item(),
    })

    for name, f in TARGETS.items():
        y_tr, y_va, y_te = f(x_train), f(x_val), f(x_test)
        c_qr, c_svd, t_qr = least_squares(A_tr, y_tr)
        runs.append({"method": "LS", "target": name, "G": G, "k": K, "seed": None,
                     "num_params": M, "time_s": t_qr,
                     "qr_vs_svd_max_abs_diff": (c_qr - c_svd).abs().max().item(),
                     **metrics(c_qr, A_tr, A_va, A_te, y_tr, y_va, y_te)})
        curves[(name, G, "LS")] = (A_te @ c_qr)

        for seed in GD_SEEDS:
            c0 = 0.1 * torch.randn(M, generator=torch.Generator().manual_seed(seed), dtype=DTYPE)
            c_gd, t_gd = gradient_descent(A_tr, y_tr, c0, lr, NUM_STEPS)
            runs.append({"method": "GD", "target": name, "G": G, "k": K, "seed": seed,
                         "num_params": M, "time_s": t_gd, "num_steps": NUM_STEPS, "lr": lr,
                         "dist_to_LS_max_abs": (c_gd - c_qr).abs().max().item(),
                         "train_loss_gap_to_LS": ((A_tr @ c_gd - y_tr) ** 2).mean().item()
                                                 - ((A_tr @ c_qr - y_tr) ** 2).mean().item(),
                         **metrics(c_gd, A_tr, A_va, A_te, y_tr, y_va, y_te)})
            curves[(name, G, f"GD seed {seed}")] = (A_te @ c_gd)

# ---------------------------------------------------------------- figure: fitted curves
fig, axes = plt.subplots(len(TARGETS), len(GS), figsize=(11, 7.5), sharex=True)
for i, (name, f) in enumerate(TARGETS.items()):
    for j, G in enumerate(GS):
        ax = axes[i, j]
        ax.plot(x_test, f(x_test), color="0.6", lw=3, label="target")
        ax.plot(x_test, curves[(name, G, "LS")], color="C0", lw=1.2, label="LS (QR)")
        for s in GD_SEEDS:
            ax.plot(x_test, curves[(name, G, f"GD seed {s}")], "--", lw=0.9,
                    label=f"GD seed {s}")
        ax.set_title(f"{name}, G = {G}, k = {K}", fontsize=9)
        if i == len(TARGETS) - 1:
            ax.set_xlabel("x")
axes[0, 0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "figures" / "exp2_fitted_curves.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- figure: test RMSE vs G
fig, ax = plt.subplots(figsize=(5.5, 3.5))
for idx, name in enumerate(TARGETS):
    ls = [r["test_rmse"] for r in runs if r["method"] == "LS" and r["target"] == name]
    ax.loglog(GS, ls, "o-", color=f"C{idx}", label=f"{name} LS")
    for s in GD_SEEDS:
        gd = [r["test_rmse"] for r in runs if r["method"] == "GD" and r["target"] == name and r["seed"] == s]
        ax.loglog(GS, gd, "x", color=f"C{idx}", ms=6, label=f"{name} GD" if s == 0 else None)
ax.set_xlabel("G (number of grid intervals)")
ax.set_ylabel("test RMSE")
ax.set_xticks(GS)
ax.set_xticklabels(GS)
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "figures" / "exp2_test_rmse_vs_G.png", dpi=150)
plt.close(fig)

env = {"torch": torch.__version__, "python": sys.version.split()[0], "dtype": str(DTYPE),
       "device": "cpu", "data_seed": DATA_SEED, "gd_seeds": GD_SEEDS, "num_steps": NUM_STEPS}
with open(OUT / "raw" / "exp2_results.json", "w") as fh:
    json.dump({"env": env, "design": design, "runs": runs}, fh, indent=2)

# ---------------------------------------------------------------- console summary
print("design matrices:")
for d in design:
    print(f"  G={d['G']:2d}  params={d['num_params']:2d}  rank={d['rank_A']}  cond(A)={d['cond_A']:.3g}  "
          f"zero cols={d['zero_columns']}  contraction/step={d['predicted_contraction_per_step']:.6f}")
print()
print(f"{'target':14s} {'G':>3s} {'method':6s} {'seed':>4s} {'train':>10s} {'val':>10s} {'test':>10s} "
      f"{'max err':>10s} {'|c-c_LS|':>10s} {'time s':>8s}")
for r in runs:
    seed = "" if r["seed"] is None else str(r["seed"])
    dist = f"{r['dist_to_LS_max_abs']:.2e}" if r["method"] == "GD" else f"{r['qr_vs_svd_max_abs_diff']:.1e}*"
    print(f"{r['target']:14s} {r['G']:3d} {r['method']:6s} {seed:>4s} {r['train_rmse']:10.3e} "
          f"{r['val_rmse']:10.3e} {r['test_rmse']:10.3e} {r['test_max_abs_err']:10.3e} {dist:>10s} {r['time_s']:8.3f}")
print("* for LS rows: max |c_QR - c_SVD|")
