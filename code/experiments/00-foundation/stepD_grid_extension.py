"""Step D: grid extension (Liu et al. Sec. 2.4, eq. 2.16) on the toy example of step C.

Decisions (2026-10-21):
  - Grid schedule G = 3 -> 5 -> 10 -> 20 -> 50, 200 LBFGS steps per stage (paper: every 200
    LBFGS steps; the paper's schedule continues to 1000, truncated here for compute).
  - Seeds 0, 1, 2 (fixed in advance, all reported).
  - Refit (eq. 2.16): for every edge, the new coefficients minimize the squared difference
    between the fine and the coarse spline over the inputs that edge actually receives on the
    TRAINING set (the paper only says "some distribution of x"; this is our choice).
    Solved with torch.linalg.lstsq (driver 'gelsd'; minimum-norm solution if rank-deficient).
    Only the spline part is refit; w_b and w_s are kept.
  - Within each stage the grid is fixed on [-1, 1]; no on-the-fly grid update (departure from
    the paper, Sec. 2.2 (3)).
  - Everything else as in step C: same data (DATA_SEED), paper-spec init, k = 3,
    torch.optim.LBFGS with the same settings, MSE, float64.

Recorded: train and test RMSE after every step; at every extension, the loss just before and
just after the refit, the refit error on the training inputs, and the rank of each fine design
matrix; final gradient norm per stage; hidden values outside [-1, 1].

Run from the repository root:
    python code/experiments/00-foundation/stepD_grid_extension.py ARCH SEED [SEED ...]
"""

import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bspline import bspline_basis, extend_grid  # noqa: E402
from kan import init_kan, kan_forward  # noqa: E402
import stepC_toy_example as C  # noqa: E402  (same data, settings and target)

OUT = ROOT / "results" / "00-foundation" / "raw"
DTYPE, K = C.DTYPE, C.K
SCHEDULE = [3, 5, 10, 20, 50]
STEPS_PER_STAGE = 200
torch.set_num_threads(1)


def rmse(layers, t, X, Y):
    with torch.no_grad():
        return torch.sqrt(((kan_forward(X, layers, t, K) - Y) ** 2).mean()).item()


def extend_layers(layers, t_old, t_new, X):
    """Refit every edge's spline on the fine grid (eq. 2.16), sampled at the training inputs."""
    new_layers, refit_info = [], []
    with torch.no_grad():
        _, hidden = kan_forward(X, layers, t_old, K, return_hidden=True)
        for l, layer in enumerate(layers):
            s = hidden[l]                                            # (N, in) inputs of layer l
            B_old = bspline_basis(s, t_old, K)                       # (N, in, M_old)
            B_new = bspline_basis(s, t_new, K)                       # (N, in, M_new)
            out_dim, in_dim, _ = layer["c"].shape
            M_new = B_new.shape[-1]
            c_new = torch.empty(out_dim, in_dim, M_new, dtype=DTYPE)
            for i in range(in_dim):
                V = B_old[:, i, :] @ layer["c"][:, i, :].T           # (N, out): coarse spline values
                A = B_new[:, i, :]                                   # (N, M_new)
                sol = torch.linalg.lstsq(A, V, driver="gelsd").solution   # (M_new, out)
                c_new[:, i, :] = sol.T
                resid = A @ sol - V
                refit_info.append({"layer": l, "input": i, "rank": int(torch.linalg.matrix_rank(A)),
                                   "num_basis": M_new,
                                   "refit_max_abs_err": resid.abs().max().item(),
                                   "refit_rmse": torch.sqrt((resid ** 2).mean()).item(),
                                   "frac_inputs_outside_[-1,1]": ((s[:, i] < -1) | (s[:, i] > 1)).double().mean().item()})
            new_layers.append({"c": c_new, "w_b": layer["w_b"].clone(), "w_s": layer["w_s"].clone()})
    return new_layers, refit_info


def run(widths, seed):
    G = SCHEDULE[0]
    t = extend_grid(G, K, -1.0, 1.0, DTYPE)
    layers = init_kan(widths, G, K, seed=seed)
    log = {"arch": str(widths).replace(" ", ""), "seed": seed, "schedule": SCHEDULE,
           "steps_per_stage": STEPS_PER_STAGE, "train_rmse": [], "test_rmse": [], "stage_G": [],
           "extensions": [], "stage_final_grad_norm": [], "wall_time_s": None}
    t0 = time.perf_counter()
    for stage, G in enumerate(SCHEDULE):
        if stage > 0:
            t_new = extend_grid(G, K, -1.0, 1.0, DTYPE)
            before = (rmse(layers, t, C.X_train, C.Y_train), rmse(layers, t, C.X_test, C.Y_test))
            layers, info = extend_layers(layers, t, t_new, C.X_train)
            t = t_new
            after = (rmse(layers, t, C.X_train, C.Y_train), rmse(layers, t, C.X_test, C.Y_test))
            log["extensions"].append({"to_G": G, "train_rmse_before": before[0], "train_rmse_after": after[0],
                                      "test_rmse_before": before[1], "test_rmse_after": after[1],
                                      "edges": info})
        params = [p.requires_grad_(True) for layer in layers for p in layer.values()]
        opt = torch.optim.LBFGS(params, **C.LBFGS_KW)

        def closure():
            opt.zero_grad()
            loss = ((kan_forward(C.X_train, layers, t, K) - C.Y_train) ** 2).mean()
            loss.backward()
            return loss

        for _ in range(STEPS_PER_STAGE):
            opt.step(closure)
            log["train_rmse"].append(rmse(layers, t, C.X_train, C.Y_train))
            log["test_rmse"].append(rmse(layers, t, C.X_test, C.Y_test))
            log["stage_G"].append(G)
        loss = ((kan_forward(C.X_train, layers, t, K) - C.Y_train) ** 2).mean()
        grads = torch.autograd.grad(loss, params)
        log["stage_final_grad_norm"].append(torch.sqrt(sum((g ** 2).sum() for g in grads)).item())
        layers = [{k_: v.detach() for k_, v in layer.items()} for layer in layers]
        print(f"{log['arch']} seed={seed} G={G:2d}  train={log['train_rmse'][-1]:.3e}  "
              f"test={log['test_rmse'][-1]:.3e}  |grad|={log['stage_final_grad_norm'][-1]:.2e}", flush=True)
    log["wall_time_s"] = time.perf_counter() - t0
    with torch.no_grad():
        _, hidden = kan_forward(C.X_train, layers, t, K, return_hidden=True)
    log["final_hidden_out_of_grid_fraction"] = ((hidden[1] < -1) | (hidden[1] > 1)).double().mean().item()
    return log


if __name__ == "__main__":
    arch = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]]
    env = {"torch": torch.__version__, "python": sys.version.split()[0], "dtype": str(DTYPE),
           "device": "cpu", "threads": 1, "data_seed": C.DATA_SEED, "lbfgs": C.LBFGS_KW, "k": K}
    for seed in seeds:
        log = run(C.WIDTHS[arch], seed)
        fname = f"stepD_{arch.strip('[]').replace(',', '-')}_seed{seed}.json"
        with open(OUT / fname, "w") as fh:
            json.dump({"env": env, "run": log}, fh)
