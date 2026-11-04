"""Summaries and figures for steps C and D, computed ONLY from the saved raw JSON files.

Run from the repository root after stepC_toy_example.py and stepD_grid_extension.py:
    python code/experiments/00-foundation/analyze_stepC_D.py
Writes results/00-foundation/raw/stepC_D_summary.txt and figures in results/00-foundation/figures/.
"""

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "00-foundation" / "raw"
FIG = ROOT / "results" / "00-foundation" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ARCHS = ["2-5-1", "2-1-1"]
lines = []


def out(s=""):
    print(s)
    lines.append(s)


# ------------------------------------------------------------------------------ step C
runs_c = []
for f in sorted(RAW.glob("stepC_*_G*.json")):
    runs_c += json.loads(f.read_text())["runs"]

out("STEP C  fixed grid, separate training per G, 10 seeds each (all runs listed in the JSON files)")
out(f"{'arch':8s} {'G':>3s} {'n':>3s} {'params':>6s} {'test RMSE median':>17s} {'min':>10s} {'max':>10s} "
    f"{'train med':>10s} {'max |grad|':>10s} {'NaN':>4s} {'out-of-grid mean':>16s}")
groups = {}
for r in runs_c:
    groups.setdefault((r["arch"], r["G"]), []).append(r)
for (arch, G) in sorted(groups, key=lambda a: (a[0], a[1])):
    g = groups[(arch, G)]
    te = [r["test_rmse"] for r in g]
    tr = [r["train_rmse"] for r in g]
    out(f"{arch:8s} {G:3d} {len(g):3d} {g[0]['num_params']:6d} {statistics.median(te):17.3e} {min(te):10.3e} "
        f"{max(te):10.3e} {statistics.median(tr):10.3e} {max(r['final_grad_norm'] for r in g):10.2e} "
        f"{sum(r['any_nan'] for r in g):4d} {statistics.mean(r['hidden_out_of_grid_fraction'] for r in g):16.3f}")
out()
THRESH = 0.05   # descriptive cut-off chosen after seeing the bimodal [2,1,1] results; not a tuned quantity
out(f"[2,1,1] seeds with test RMSE < {THRESH} (threshold chosen for description only):")
for G in sorted({G for (a, G) in groups if a == "[2,1,1]"}):
    good = [r["seed"] for r in groups[("[2,1,1]", G)] if r["test_rmse"] < THRESH]
    out(f"  G={G:2d}: {len(good)}/10  seeds {good}")
out()

if runs_c:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for idx, arch in enumerate(["[2,5,1]", "[2,1,1]"]):
        Gs = sorted({G for (a, G) in groups if a == arch})
        if not Gs:
            continue
        for G in Gs:
            te = [r["test_rmse"] for r in groups[(arch, G)]]
            ax.scatter([G] * len(te), te, s=10, color=f"C{idx}", alpha=0.6)
        ax.plot(Gs, [statistics.median([r["test_rmse"] for r in groups[(arch, G)]]) for G in Gs],
                "-", color=f"C{idx}", label=f"KAN {arch} (median of 10 seeds; dots = seeds)")
    ax.set_xscale("log"); ax.set_yscale("log")
    allG = sorted({G for (_, G) in groups})
    ax.set_xticks(allG); ax.set_xticklabels(allG)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("G (fixed grid)"); ax.set_ylabel("test RMSE")
    ax.set_title("exp(sin(pi x) + y^2), fixed grid, LBFGS 200 steps", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "stepC_test_rmse_vs_G.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(13, 5.5), sharey=True)
    for i, arch in enumerate(["[2,5,1]", "[2,1,1]"]):
        for j, G in enumerate(sorted({G for (_, G) in groups})):
            ax = axes[i, j]
            for r in groups.get((arch, G), []):
                ax.semilogy([v ** 0.5 for v in r["loss_curve"]], lw=0.8)
            ax.set_title(f"{arch}, G = {G}", fontsize=9)
            if i == 1:
                ax.set_xlabel("LBFGS step")
        axes[i, 0].set_ylabel("train RMSE")
    fig.tight_layout(); fig.savefig(FIG / "stepC_train_curves.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------------------ step D
runs_d = [json.loads(f.read_text())["run"] for f in sorted(RAW.glob("stepD_*_seed*.json"))]
out("STEP D  grid extension 3 -> 5 -> 10 -> 20 -> 50, 200 LBFGS steps per stage, seeds 0-2")
for r in runs_d:
    out(f"{r['arch']} seed {r['seed']}: final train {r['train_rmse'][-1]:.3e}, final test {r['test_rmse'][-1]:.3e}, "
        f"wall {r['wall_time_s']:.0f}s, final hidden out-of-grid fraction {r['final_hidden_out_of_grid_fraction']:.3f}")
    for G, gn, s in zip(r["schedule"], r["stage_final_grad_norm"], range(len(r["schedule"]))):
        end = (s + 1) * r["steps_per_stage"] - 1
        out(f"    stage G={G:2d}: end train {r['train_rmse'][end]:.3e}, end test {r['test_rmse'][end]:.3e}, |grad| {gn:.2e}")
    for e in r["extensions"]:
        worst = max(e["edges"], key=lambda d: d["refit_max_abs_err"])
        deficient = sum(d["rank"] < d["num_basis"] for d in e["edges"])
        out(f"    extend to G={e['to_G']:2d}: train {e['train_rmse_before']:.3e} -> {e['train_rmse_after']:.3e}, "
            f"test {e['test_rmse_before']:.3e} -> {e['test_rmse_after']:.3e}; worst edge refit max err "
            f"{worst['refit_max_abs_err']:.2e} (layer {worst['layer']}, input {worst['input']}, "
            f"{100 * worst['frac_inputs_outside_[-1,1]']:.1f}% inputs outside [-1,1]); "
            f"rank-deficient input groups: {deficient}/{len(e['edges'])}")
out()

if runs_d:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, arch in zip(axes, ["[2,5,1]", "[2,1,1]"]):
        for r in [r for r in runs_d if r["arch"] == arch]:
            ax.semilogy(r["train_rmse"], lw=0.9, label=f"train, seed {r['seed']}")
            ax.semilogy(r["test_rmse"], "--", lw=0.9, label=f"test, seed {r['seed']}")
            for s in range(1, len(r["schedule"])):
                ax.axvline(s * r["steps_per_stage"], color="0.85", lw=0.6, zorder=0)
        ax.set_title(f"KAN {arch}, grid extension G = 3,5,10,20,50", fontsize=9)
        ax.set_xlabel("LBFGS step")
        ax.legend(fontsize=6, ncol=2)
    axes[0].set_ylabel("RMSE")
    fig.tight_layout(); fig.savefig(FIG / "stepD_grid_extension_curves.png", dpi=150); plt.close(fig)

(RAW / "stepC_D_summary.txt").write_text("\n".join(lines) + "\n")
