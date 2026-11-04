"""Figures for the hidden-partition diagnostic, read only from hidden_partition.json.

Run from the repository root after diag_hidden_partition.py:
    python code/experiments/00-foundation/plot_hidden_partition.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "00-foundation" / "raw" / "hidden-partition"
OUT = ROOT / "results" / "00-foundation" / "figures"
rows = json.loads((RAW / "hidden_partition.json").read_text())["rows"]
markers = {3: "o", 5: "s", 10: "^", 20: "D"}
colors = {"[2,5,1]": "C0", "[2,1,1]": "C1"}

# 1. final outside-full-support fraction vs test RMSE
fig, ax = plt.subplots(figsize=(6.2, 4.0))
for arch in colors:
    for G, m in markers.items():
        g = [r for r in rows if r["arch"] == arch and r["G"] == G]
        ax.scatter([r["final_outside_full_support_fraction"] for r in g], [r["test_rmse"] for r in g],
                   marker=m, s=28, facecolors="none", edgecolors=colors[arch], label=f"{arch} G={G}")
ax.axhline(0.05, color="0.6", ls="--", lw=0.8)
ax.text(0.001, 0.055, "0.05: post-hoc descriptive threshold", fontsize=7, color="0.4")
ax.set_xscale("symlog", linthresh=1e-3)
ax.set_xlim(left=-3e-4)
ax.set_yscale("log")
ax.set_xlabel("final fraction of hidden values outside the full support")
ax.set_ylabel("test RMSE")
ax.set_title("Step C, all 80 saved runs (final parameters)", fontsize=9)
ax.legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "hidden_outside_full_vs_test_rmse.png", dpi=150)
plt.close(fig)

# 2. init vs final, two time points only
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
for ax, key, title in [(axes[0], "outside_core_fraction", "outside core [-1, 1]"),
                       (axes[1], "outside_full_support_fraction", "outside full support")]:
    for r in rows:
        ax.plot([0, 1], [r[f"init_{key}"], r[f"final_{key}"]], color=colors[r["arch"]], lw=0.6, alpha=0.6,
                marker=markers[r["G"]], ms=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["init", "final"])
    ax.set_xlim(-0.2, 1.2)
    ax.set_title(title + " (only two time points saved)", fontsize=9)
    ax.set_ylabel("fraction of hidden values")
axes[0].plot([], [], color="C0", label="[2,5,1]")
axes[0].plot([], [], color="C1", label="[2,1,1]")
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "hidden_partition_init_vs_final.png", dpi=150)
plt.close(fig)
print("figures written")
