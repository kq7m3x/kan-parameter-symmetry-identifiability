"""Hidden-value partition diagnostic for all saved Step C runs (no retraining).

For every run (arch, G, seed) the hidden values entering layer 2 are recomputed on the
training inputs at two time points only:
  init  : parameters regenerated with init_kan(widths, G, k, seed) -- the same deterministic
          initialisation used by stepC_toy_example.py
  final : parameters loaded from final_params in the saved JSON
Intermediate parameters were not saved, so no trajectory is (or can be) reported.

Three regions for a hidden value z (k = 3, h = 2/G, knots tau_0 .. tau_{G+2k}):
  core            z in [-1, 1]                      partition of unity holds
  outside core,   z in [tau_0, -1) or (1, tau_{G+2k})  spline generally non-zero, basis sum != 1
  inside full support
  outside full    z < tau_0 or z >= tau_{G+2k}      every B-spline is 0
  support
Recorded per run: hidden min/max, outside_core_fraction, outside_full_support_fraction,
basis-sum min / median / 5% quantile, plus the saved train/test RMSE and gradient norm.

Run from the repository root (after stepC_toy_example.py):
    python code/experiments/00-foundation/diag_hidden_partition.py
Writes results/00-foundation/raw/hidden-partition/hidden_partition.{json,csv} and a summary.
"""

import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "00-foundation" / "raw"
OUT = RAW / "hidden-partition"
sys.path.insert(0, str(ROOT / "code" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bspline import bspline_basis, extend_grid  # noqa: E402
from kan import init_kan, kan_forward, unflatten  # noqa: E402
import stepC_toy_example as C  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
THRESH = 0.05   # post-hoc descriptive label only (chosen after seeing the Step C results)


def stats(layers, t, k):
    with torch.no_grad():
        _, hidden = kan_forward(C.X_train, layers, t, k, return_hidden=True)
        z = hidden[1]
        lo_full, hi_full = t[0].item(), t[-1].item()
        out_core = ((z < -1) | (z > 1)).double().mean().item()
        out_full = ((z < lo_full) | (z >= hi_full)).double().mean().item()
        s = bspline_basis(z, t, k).sum(dim=-1).flatten()
        return {"hidden_min": z.min().item(), "hidden_max": z.max().item(),
                "outside_core_fraction": out_core, "outside_full_support_fraction": out_full,
                "basis_sum_min": s.min().item(), "basis_sum_median": s.median().item(),
                "basis_sum_q05": torch.quantile(s, 0.05).item()}


rows = []
for f in sorted(RAW.glob("stepC_*_G*.json")):
    for r in json.loads(f.read_text())["runs"]:
        widths, G, k = C.WIDTHS[r["arch"]], r["G"], r["k"]
        t = extend_grid(G, k, -1.0, 1.0, torch.float64)
        init = init_kan(widths, G, k, seed=r["seed"])
        final = unflatten(torch.tensor(r["final_params"], dtype=torch.float64), init_kan(widths, G, k, seed=0))
        row = {"arch": r["arch"], "G": G, "k": k, "seed": r["seed"],
               "full_support": [t[0].item(), t[-1].item()],
               "train_rmse": r["train_rmse"], "test_rmse": r["test_rmse"],
               "final_grad_norm": r["final_grad_norm"],
               "label_test_rmse_below_0.05_posthoc": r["test_rmse"] < THRESH}
        for name, layers in (("init", init), ("final", final)):
            for key, v in stats(layers, t, k).items():
                row[f"{name}_{key}"] = v
        rows.append(row)

env = {"torch": torch.__version__, "python": sys.version.split()[0], "dtype": "float64",
       "time_points": ["init (regenerated from seed)", "final (saved parameters)"],
       "note": "intermediate parameters were not saved; no trajectory is reported"}
(OUT / "hidden_partition.json").write_text(json.dumps({"env": env, "rows": rows}, indent=1))
keys = [k_ for k_ in rows[0] if k_ != "full_support"]
with open(OUT / "hidden_partition.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

# ------------------------------------------------------------------ summary
lines = [f"runs: {len(rows)}   torch {env['torch']}   python {env['python']}",
         "label 'good' = test RMSE < 0.05 (post-hoc, descriptive only)", ""]
for arch in ["[2,5,1]", "[2,1,1]"]:
    for G in [3, 5, 10, 20]:
        g = [r for r in rows if r["arch"] == arch and r["G"] == G]
        good = [r for r in g if r["label_test_rmse_below_0.05_posthoc"]]
        bad = [r for r in g if not r["label_test_rmse_below_0.05_posthoc"]]
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        lines.append(f"{arch} G={G:2d}: good {len(good)}/10  "
                     f"final out-full mean good {mean([r['final_outside_full_support_fraction'] for r in good]):.4f}  "
                     f"bad {mean([r['final_outside_full_support_fraction'] for r in bad]):.4f}  | "
                     f"final out-core mean good {mean([r['final_outside_core_fraction'] for r in good]):.3f} "
                     f"bad {mean([r['final_outside_core_fraction'] for r in bad]):.3f}")
lines.append("")
lines.append("[2,1,1] runs labelled 'bad' with final outside_full_support_fraction == 0:")
for r in rows:
    if r["arch"] == "[2,1,1]" and not r["label_test_rmse_below_0.05_posthoc"] and r["final_outside_full_support_fraction"] == 0:
        lines.append(f"  G={r['G']:2d} seed {r['seed']}: test RMSE {r['test_rmse']:.3f}, |grad| {r['final_grad_norm']:.3f}, "
                     f"out-core {r['final_outside_core_fraction']:.3f}, hidden [{r['final_hidden_min']:.3f}, {r['final_hidden_max']:.3f}]")
(OUT / "hidden_partition_summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
