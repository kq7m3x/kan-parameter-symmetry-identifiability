"""Experiment I: B-spline basis properties and coefficient-gradient check.

Part 1  basis plots for k = 1, 3 on [0, 1]; checks of nonnegativity, local support,
        partition of unity on the valid interval, and the right endpoint separately.
Part 2  Derivation I: for one edge with fixed knots, w_b, w_s,
            phi_c(x) = w_b b(x) + w_s sum_r c_r B_r(x),   L(c) = (1/N) sum_n [phi_c(x_n) - y_n]^2,
            dL/dc_r  = (2 w_s / N) sum_n [phi_c(x_n) - y_n] B_r(x_n).
        Compare the analytical gradient with autograd and central finite differences
        (steps 1e-3 ... 1e-6), in float64, at randomly chosen coefficients.

Run from the repository root:
    python code/experiments/00-foundation/exp1_basis_and_gradcheck.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "src"))
from bspline import bspline_basis, edge_function, extend_grid  # noqa: E402

OUT = ROOT / "results" / "00-foundation"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
(OUT / "raw").mkdir(parents=True, exist_ok=True)

SEED = 0
DTYPE = torch.float64
LO, HI = 0.0, 1.0
G = 5
torch.manual_seed(SEED)


# ---------------------------------------------------------------- Part 1: basis
def check_basis(k, num_points=2001):
    t = extend_grid(G, k, LO, HI, DTYPE)
    x = torch.linspace(LO, HI, num_points, dtype=DTYPE)
    B = bspline_basis(x, t, k)                       # (num_points, G + k)

    inside = x < HI                                  # valid interval without the right endpoint
    pou_err = (B[inside].sum(dim=1) - 1).abs().max().item()
    min_value = B.min().item()

    # local support: B_r must vanish outside [t_r, t_{r+k+1})
    x_wide = torch.linspace(t[0].item() - 0.1, t[-1].item() + 0.1, 4001, dtype=DTYPE)
    B_wide = bspline_basis(x_wide, t, k)
    support_violation = 0.0
    for r in range(G + k):
        outside = (x_wide < t[r]) | (x_wide >= t[r + k + 1])
        support_violation = max(support_violation, B_wide[outside, r].abs().max().item())

    right_end_sum = bspline_basis(torch.tensor([HI], dtype=DTYPE), t, k).sum().item()

    return {
        "k": k,
        "G": G,
        "num_basis": G + k,
        "partition_of_unity_max_err_on_[lo,hi)": pou_err,
        "min_value": min_value,
        "local_support_max_violation": support_violation,
        "sum_at_right_endpoint_x=hi": right_end_sum,
    }, (x, B, t)


def plot_basis(k, x, B, t):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for r in range(B.shape[1]):
        ax.plot(x, B[:, r], lw=1.2)
    ax.plot(x, B.sum(dim=1), "k--", lw=1, label="sum of basis")
    for knot in t[k: G + k + 1]:
        ax.axvline(knot.item(), color="0.85", lw=0.6, zorder=0)
    ax.set_title(f"B-spline basis, k = {k}, G = {G}, valid interval [{LO}, {HI}]")
    ax.set_xlabel("x")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"exp1_basis_k{k}.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------- Part 2: gradient check
def mse_loss(coeffs, x, y, t, k, w_b, w_s):
    y_hat = edge_function(x, coeffs, t, k, w_b, w_s)
    return ((y_hat - y) ** 2).mean()


def analytic_grad(coeffs, x, y, t, k, w_b, w_s):
    B = bspline_basis(x, t, k)                                   # (N, G + k)
    residual = edge_function(x, coeffs, t, k, w_b, w_s) - y      # (N,)
    return 2 * w_s / x.shape[0] * (B.T @ residual)               # (G + k,)


def autograd_grad(coeffs, x, y, t, k, w_b, w_s):
    c = coeffs.clone().requires_grad_(True)
    mse_loss(c, x, y, t, k, w_b, w_s).backward()
    return c.grad.detach()


def central_diff_grad(coeffs, x, y, t, k, w_b, w_s, h):
    grad = torch.zeros_like(coeffs)
    for r in range(coeffs.shape[0]):
        e = torch.zeros_like(coeffs)
        e[r] = h
        grad[r] = (mse_loss(coeffs + e, x, y, t, k, w_b, w_s)
                   - mse_loss(coeffs - e, x, y, t, k, w_b, w_s)) / (2 * h)
    return grad


def errors(g, g_ref, eps=1e-12):
    abs_err = (g - g_ref).abs().max().item()
    rel_err = ((g - g_ref).abs() / (g_ref.abs() + eps)).max().item()
    return abs_err, rel_err


def gradient_check(k, N=200, w_b=0.5, w_s=1.0):
    t = extend_grid(G, k, LO, HI, DTYPE)
    x = torch.rand(N, dtype=DTYPE) * (HI - LO) + LO
    y = torch.sin(2 * torch.pi * x)
    coeffs = 0.1 * torch.randn(G + k, dtype=DTYPE)

    g_ana = analytic_grad(coeffs, x, y, t, k, w_b, w_s)
    g_auto = autograd_grad(coeffs, x, y, t, k, w_b, w_s)

    rows = [{"compare": "autograd vs analytic", "h": None,
             "abs_err": errors(g_auto, g_ana)[0], "rel_err": errors(g_auto, g_ana)[1]}]
    for h in [1e-3, 1e-4, 1e-5, 1e-6]:
        g_fd = central_diff_grad(coeffs, x, y, t, k, w_b, w_s, h)
        abs_err, rel_err = errors(g_fd, g_ana)
        rows.append({"compare": "central diff vs analytic", "h": h,
                     "abs_err": abs_err, "rel_err": rel_err})
    return {"k": k, "G": G, "N": N, "w_b": w_b, "w_s": w_s, "seed": SEED, "rows": rows}


# ------------------------------------------------------------------------- main
if __name__ == "__main__":
    basis_results = []
    for k in [1, 3]:
        result, (x, B, t) = check_basis(k)
        basis_results.append(result)
        plot_basis(k, x, B, t)

    grad_results = [gradient_check(k) for k in [1, 3]]

    print("== Part 1: basis checks ==")
    for r in basis_results:
        for key, value in r.items():
            print(f"  {key:40s} {value}")
        print()

    print("== Part 2: gradient check (float64, max over coefficients) ==")
    for g in grad_results:
        print(f"  k = {g['k']}, G = {g['G']}, N = {g['N']}, w_b = {g['w_b']}, w_s = {g['w_s']}, seed = {g['seed']}")
        for row in g["rows"]:
            h = "" if row["h"] is None else f"h = {row['h']:.0e}"
            print(f"    {row['compare']:26s} {h:10s} abs = {row['abs_err']:.2e}  rel = {row['rel_err']:.2e}")
        print()

    env = {"torch": torch.__version__, "python": sys.version.split()[0],
           "dtype": str(DTYPE), "device": "cpu", "seed": SEED}
    with open(OUT / "raw" / "exp1_results.json", "w") as f:
        json.dump({"env": env, "basis": basis_results, "gradient_check": grad_results}, f, indent=2)
