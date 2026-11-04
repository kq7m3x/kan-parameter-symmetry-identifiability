"""Diagnostic for step D: where does the grid-extension refit error come from?

Hypothesis (to be tested, not assumed): the large refit errors in step D come from edge inputs
OUTSIDE the grid range [-1, 1]. Outside [lo, hi] the coarse spline is still non-zero up to
lo - k h_coarse (and hi + k h_coarse), while the fine spline vanishes beyond lo - k h_fine, so it
cannot match there; inside [lo, hi] a nested refinement (G -> 2G) should be exact.

Test: take the trained step-C networks at G = 10 (all 10 seeds, both architectures, parameters
loaded from the saved JSON), refit every edge to G = 20 exactly as stepD_grid_extension.py does,
and report the refit error separately on training inputs inside and outside [-1, 1].

Run from the repository root:
    python code/experiments/00-foundation/diag_refit_inside_outside.py
"""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RAW = ROOT / "results" / "00-foundation" / "raw"
sys.path.insert(0, str(ROOT / "code" / "src"))
sys.path.insert(0, str(HERE))
from bspline import bspline_basis, extend_grid  # noqa: E402
from kan import init_kan, kan_forward, unflatten  # noqa: E402
import stepC_toy_example as C  # noqa: E402

K, G_OLD, G_NEW = 3, 10, 20
t_old = extend_grid(G_OLD, K, -1.0, 1.0, torch.float64)
t_new = extend_grid(G_NEW, K, -1.0, 1.0, torch.float64)
rows = []
for arch in ["[2,5,1]", "[2,1,1]"]:
    runs = json.loads((RAW / f"stepC_{arch.strip('[]').replace(',', '-')}_G{G_OLD}.json").read_text())["runs"]
    for r in runs:
        layers = unflatten(torch.tensor(r["final_params"], dtype=torch.float64),
                           init_kan(C.WIDTHS[arch], G_OLD, K, seed=0))
        with torch.no_grad():
            _, hidden = kan_forward(C.X_train, layers, t_old, K, return_hidden=True)
            for l, layer in enumerate(layers):
                s = hidden[l]
                B_old, B_new = bspline_basis(s, t_old, K), bspline_basis(s, t_new, K)
                for i in range(s.shape[1]):
                    V = B_old[:, i, :] @ layer["c"][:, i, :].T
                    A = B_new[:, i, :]
                    sol = torch.linalg.lstsq(A, V, driver="gelsd").solution
                    err = (A @ sol - V).abs().max(dim=1).values          # per sample, max over outputs
                    inside = (s[:, i] >= -1) & (s[:, i] <= 1)
                    rows.append({"arch": arch, "seed": r["seed"], "layer": l, "input": i,
                                 "n_inside": int(inside.sum()), "n_outside": int((~inside).sum()),
                                 "max_err_inside": err[inside].max().item() if inside.any() else None,
                                 "max_err_outside": err[~inside].max().item() if (~inside).any() else None})

json.dump(rows, open(RAW / "diag_refit_inside_outside.json", "w"), indent=1)
ins = [x["max_err_inside"] for x in rows if x["max_err_inside"] is not None]
out = [x["max_err_outside"] for x in rows if x["max_err_outside"] is not None]
print(f"edges x seeds analysed: {len(rows)}")
print(f"max refit error over inputs INSIDE [-1,1]:  {max(ins):.2e}  (over {len(ins)} edge inputs)")
print(f"max refit error over inputs OUTSIDE [-1,1]: {max(out):.2e}  (over {len(out)} edge inputs with any outside)")
print(f"median of per-edge max error outside: {sorted(out)[len(out)//2]:.2e}")
clean = [x["max_err_inside"] for x in rows if x["n_outside"] == 0]
mixed = [x["max_err_inside"] for x in rows if x["n_outside"] > 0]
print(f"edge inputs whose samples are ALL inside [-1,1]: {len(clean)}; max refit error {max(clean):.2e}")
print(f"edge inputs with SOME samples outside: {len(mixed)}; refit error on their INSIDE samples "
      f"ranges {min(mixed):.2e} .. {max(mixed):.2e}")
