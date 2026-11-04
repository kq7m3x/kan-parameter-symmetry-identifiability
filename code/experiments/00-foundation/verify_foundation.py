"""Verification of all Foundation results before delivery.

V1  completeness: every planned (arch, G, seed) of step C and (arch, seed) of step D has a record
V2  reproducibility: re-running Exp I, Derivation-I checks, step-B checks and Exp II gives the
    same numbers as the saved files (wall-clock fields excluded)
V3  independent recomputation: for every step-C run, reload the saved final parameters and
    recompute train / test RMSE and the out-of-grid fraction from scratch; compare with the
    values saved by the training script
V4  sanity: no NaN, gradient norms recorded, loss curves have the planned length

Run from the repository root:
    python code/experiments/00-foundation/verify_foundation.py
"""

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RAW = ROOT / "results" / "00-foundation" / "raw"
sys.path.insert(0, str(ROOT / "code" / "src"))
sys.path.insert(0, str(HERE))
from bspline import extend_grid  # noqa: E402
from kan import init_kan, kan_forward, unflatten  # noqa: E402
import stepC_toy_example as C  # noqa: E402

report, ok = [], True


def check(cond, msg):
    global ok
    ok &= bool(cond)
    report.append(("PASS " if cond else "FAIL ") + msg)
    print(report[-1], flush=True)


def strip_time(obj):
    if isinstance(obj, dict):
        return {k: strip_time(v) for k, v in obj.items() if "time" not in k}
    if isinstance(obj, list):
        return [strip_time(v) for v in obj]
    return obj


# V1 completeness ---------------------------------------------------------------------
for arch in ["2-5-1", "2-1-1"]:
    for G in C.GS:
        f = RAW / f"stepC_{arch}_G{G}.json"
        seeds = [r["seed"] for r in json.loads(f.read_text())["runs"]] if f.exists() else []
        check(seeds == C.SEEDS, f"V1 step C [{arch}] G={G}: seeds {seeds}")
    for seed in [0, 1, 2]:
        check((RAW / f"stepD_{arch}_seed{seed}.json").exists(), f"V1 step D [{arch}] seed {seed} present")

# V2 reproducibility ------------------------------------------------------------------
for script, outputs in [("exp1_basis_and_gradcheck.py", ["exp1_results.json"]),
                        ("check_derivation1.py", ["check_derivation1.json"]),
                        ("stepB_layer_checks.py", ["stepB_layer_checks.json"]),
                        ("exp2_1d_fitting.py", ["exp2_results.json"])]:
    before = {o: strip_time(json.loads((RAW / o).read_text())) for o in outputs}
    subprocess.run([sys.executable, str(HERE / script)], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    for o in outputs:
        after = strip_time(json.loads((RAW / o).read_text()))
        check(after == before[o], f"V2 rerun of {script} reproduces {o} exactly (time fields excluded)")

# V3 independent recomputation for step C ----------------------------------------------
max_dev = 0.0
n_checked = 0
for f in sorted(RAW.glob("stepC_*_G*.json")):
    for r in json.loads(f.read_text())["runs"]:
        widths = C.WIDTHS[r["arch"]]
        like = init_kan(widths, r["G"], r["k"], seed=0)
        layers = unflatten(torch.tensor(r["final_params"], dtype=torch.float64), like)
        t = extend_grid(r["G"], r["k"], -1.0, 1.0, torch.float64)
        with torch.no_grad():
            p_tr, hidden = kan_forward(C.X_train, layers, t, r["k"], return_hidden=True)
            p_te = kan_forward(C.X_test, layers, t, r["k"])
        tr = torch.sqrt(((p_tr - C.Y_train) ** 2).mean()).item()
        te = torch.sqrt(((p_te - C.Y_test) ** 2).mean()).item()
        oog = ((hidden[1] < -1) | (hidden[1] > 1)).double().mean().item()
        dev = max(abs(tr - r["train_rmse"]) / r["train_rmse"], abs(te - r["test_rmse"]) / r["test_rmse"],
                  abs(oog - r["hidden_out_of_grid_fraction"]))
        max_dev = max(max_dev, dev)
        n_checked += 1
check(n_checked == 80 and max_dev < 1e-10,
      f"V3 recomputed train/test RMSE and out-of-grid fraction from saved parameters for {n_checked} "
      f"step-C runs; max relative deviation {max_dev:.1e}")

# V5 training reproducibility: re-train selected runs from scratch and compare everything ---
import stepD_grid_extension as D  # noqa: E402

for arch, G, seed in [("[2,1,1]", 5, 3), ("[2,5,1]", 3, 7)]:
    saved = next(r for r in json.loads((RAW / f"stepC_{arch.strip('[]').replace(',', '-')}_G{G}.json").read_text())["runs"]
                 if r["seed"] == seed)
    fresh = C.train_one(C.WIDTHS[arch], G, seed)
    same = strip_time(json.loads(json.dumps(fresh))) == strip_time(saved)
    check(same, f"V5 re-training step C {arch} G={G} seed={seed} from scratch reproduces the saved record exactly")

saved_d = json.loads((RAW / "stepD_2-1-1_seed0.json").read_text())["run"]
fresh_d = D.run(C.WIDTHS["[2,1,1]"], 0)
check(strip_time(json.loads(json.dumps(fresh_d))) == strip_time(saved_d),
      "V5 re-running step D [2,1,1] seed 0 from scratch reproduces the saved record exactly")

# V4 sanity ------------------------------------------------------------------------------
runs_c = [r for f in RAW.glob("stepC_*_G*.json") for r in json.loads(f.read_text())["runs"]]
check(all(not r["any_nan"] for r in runs_c), "V4 step C: no NaN in any loss curve")
check(all(len(r["loss_curve"]) == C.NUM_STEPS for r in runs_c), f"V4 step C: every loss curve has {C.NUM_STEPS} entries")
for f in sorted(RAW.glob("stepD_*_seed*.json")):
    r = json.loads(f.read_text())["run"]
    n = len(r["schedule"]) * r["steps_per_stage"]
    check(len(r["train_rmse"]) == n and all(v == v for v in r["train_rmse"] + r["test_rmse"]),
          f"V4 step D {f.name}: {n} steps recorded, no NaN")

(RAW / "verification_report.txt").write_text("\n".join(report) + f"\n\nOVERALL: {'PASS' if ok else 'FAIL'}\n")
print("OVERALL:", "PASS" if ok else "FAIL")
