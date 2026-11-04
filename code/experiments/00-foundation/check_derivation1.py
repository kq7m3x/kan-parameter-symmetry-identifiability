"""Numerical checks of every claim in proofs/derivation-1-coefficient-gradient.tex.

Claims checked (single edge, fixed knots, fixed w_b, w_s, base function b = silu):
  (C1) grad L = (2 w_s / N) A^T e,  A_{nr} = B_r(x_n),  e = phi_c(x) - y
  (C2) Hessian of L in c is the constant matrix (2 w_s^2 / N) A^T A
  (C3) central differences are exact up to round-off because L is quadratic in c:
       the truncation term vanishes, so the error should not shrink like h**2
  (C4) if no data point lies in the support of B_r, column r of A is zero, so
       rank(A) < G + k and A^T A has a zero eigenvalue
  (C5) the Hessian is independent of c (evaluated at two different c)

Run from the repository root:
    python code/experiments/00-foundation/check_derivation1.py
"""

import json
import sys
from pathlib import Path

import torch
from torch.autograd.functional import hessian

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "src"))
from bspline import bspline_basis, edge_function, extend_grid  # noqa: E402

OUT = ROOT / "results" / "00-foundation" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

DTYPE = torch.float64
SEED = 0
torch.manual_seed(SEED)

G, k, N = 5, 3, 200
w_b, w_s = 0.5, 1.7          # w_s != 1 on purpose, so the w_s factors are actually tested
lo, hi = 0.0, 1.0

t = extend_grid(G, k, lo, hi, DTYPE)
x = torch.rand(N, dtype=DTYPE) * (hi - lo) + lo
y = torch.sin(2 * torch.pi * x)
A = bspline_basis(x, t, k)                                  # (N, G + k)


def loss(c, x=x, y=y):
    return ((edge_function(x, c, t, k, w_b, w_s) - y) ** 2).mean()


results = {"setup": {"G": G, "k": k, "N": N, "w_b": w_b, "w_s": w_s, "seed": SEED,
                     "torch": torch.__version__, "dtype": str(DTYPE)}}

# (C1) gradient formula vs autograd
c = 0.1 * torch.randn(G + k, dtype=DTYPE)
e = edge_function(x, c, t, k, w_b, w_s) - y
g_formula = 2 * w_s / N * (A.T @ e)
c_req = c.clone().requires_grad_(True)
loss(c_req).backward()
results["C1_grad_max_abs_diff"] = (g_formula - c_req.grad).abs().max().item()

# (C2) Hessian formula vs autograd Hessian
H_formula = 2 * w_s**2 / N * (A.T @ A)
H_auto = hessian(loss, c)
results["C2_hessian_max_abs_diff"] = (H_formula - H_auto).abs().max().item()

# (C5) Hessian independent of c
c2 = 3.0 * torch.randn(G + k, dtype=DTYPE)
results["C5_hessian_change_between_two_c"] = (hessian(loss, c2) - H_auto).abs().max().item()

# (C3) central-difference error vs h: for a quadratic the truncation term vanishes,
# so the error should NOT shrink like h^2; it should be round-off dominated.
rows = []
for h in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
    g_fd = torch.zeros_like(c)
    for r in range(G + k):
        d = torch.zeros_like(c)
        d[r] = h
        g_fd[r] = (loss(c + d) - loss(c - d)) / (2 * h)
    rows.append({"h": h, "max_abs_err": (g_fd - g_formula).abs().max().item()})
results["C3_central_diff"] = rows
results["C3_loss_value"] = loss(c).item()
results["C3_machine_eps"] = torch.finfo(DTYPE).eps

# (C4) zero column -> rank deficiency: keep only data in [0, 0.5], so basis functions whose
# support lies in [0.6, 1.0 + ...] see no data
x_half = x[x < 0.5]
A_half = bspline_basis(x_half, t, k)
col_norms = A_half.abs().sum(dim=0)
eig = torch.linalg.eigvalsh(A_half.T @ A_half)
results["C4"] = {
    "num_points": int(x_half.numel()),
    "zero_columns": [int(r) for r in torch.nonzero(col_norms == 0).flatten()],
    "rank_A": int(torch.linalg.matrix_rank(A_half)),
    "num_basis": G + k,
    "smallest_eigs_AtA": [float(v) for v in eig[:4]],
}
results["C4_full_data"] = {
    "rank_A": int(torch.linalg.matrix_rank(A)),
    "num_basis": G + k,
    "cond_AtA": float(torch.linalg.cond(A.T @ A)),
}

print(json.dumps(results, indent=2))
with open(OUT / "check_derivation1.json", "w") as f:
    json.dump(results, f, indent=2)

# LaTeX macros generated from the same numbers, so the write-up never contains
# hand-copied values.
def sci(v):
    m, ex = f"{v:.2e}".split("e")
    return f"{m}\\times 10^{{{int(ex)}}}"

macros = [
    f"\\newcommand{{\\ChkSetup}}{{$G={G}$, $k={k}$, $N={N}$, $w_b={w_b}$, $w_s={w_s}$, seed {SEED}, float64}}",
    f"\\newcommand{{\\ChkGrad}}{{${sci(results['C1_grad_max_abs_diff'])}$}}",
    f"\\newcommand{{\\ChkHess}}{{${sci(results['C2_hessian_max_abs_diff'])}$}}",
    f"\\newcommand{{\\ChkHessConst}}{{${sci(results['C5_hessian_change_between_two_c']) if results['C5_hessian_change_between_two_c'] else '0'}$}}",
    f"\\newcommand{{\\ChkLoss}}{{${results['C3_loss_value']:.3f}$}}",
    "\\newcommand{\\ChkFDRows}{" + " \\\\ ".join(
        f"$10^{{{int(round(__import__('math').log10(r['h'])))}}}$ & ${sci(r['max_abs_err'])}$"
        for r in rows) + " \\\\}",
    f"\\newcommand{{\\ChkHalfN}}{{{results['C4']['num_points']}}}",
    f"\\newcommand{{\\ChkZeroCols}}{{{', '.join(str(r) for r in results['C4']['zero_columns'])}}}",
    f"\\newcommand{{\\ChkHalfRank}}{{{results['C4']['rank_A']}}}",
    f"\\newcommand{{\\ChkFullRank}}{{{results['C4_full_data']['rank_A']}}}",
    f"\\newcommand{{\\ChkNumBasis}}{{{G + k}}}",
    f"\\newcommand{{\\ChkCond}}{{${sci(results['C4_full_data']['cond_AtA'])}$}}",
]
with open(OUT / "check_derivation1_macros.tex", "w") as f:
    f.write("% generated by code/experiments/00-foundation/check_derivation1.py -- do not edit\n")
    f.write("\n".join(macros) + "\n")
