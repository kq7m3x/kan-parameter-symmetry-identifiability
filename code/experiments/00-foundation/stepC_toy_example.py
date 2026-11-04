"""Step C: toy example f(x, y) = exp(sin(pi x) + y^2) on a FIXED grid (Liu et al. Sec. 2.4).

Decisions (2026-10-21) and their sources:
  - Architectures [2, 5, 1] and [2, 1, 1] (Liu et al. Sec. 2.4, Fig. 2.3).
  - Fixed grid on [-1, 1], several G trained separately: G in {3, 5, 10, 20}.
    DELIBERATE DEPARTURE from the paper: Liu et al. update grids on the fly (Sec. 2.2 (3)) and
    use grid extension; neither is used here. Numbers are therefore NOT comparable to Fig. 2.3.
  - k = 3; initialization "paper-spec" (Sec. 2.2): w_s = 1, c ~ N(0, 0.1^2),
    w_b Xavier uniform (uniform vs normal is not stated in the paper; our choice).
  - Data: 1000 train samples (paper) and 1000 test samples, x, y ~ U[-1, 1] i.i.d.
    The paper does not state the domain or test size; these are pykan create_dataset defaults,
    used here as our assumption. Data seed fixed (DATA_SEED), same data for every run.
  - Optimizer: torch.optim.LBFGS, lr 1, history_size 10, strong Wolfe line search,
    tolerance_grad = tolerance_change = 1e-32, max_iter 20 per step, NUM_STEPS = 200 steps.
    The paper states LBFGS and 200 steps per grid size; the other settings are our choice
    (history_size / line search / tolerances follow the official pykan PDE tutorial).
  - Seeds 0-9 for initialization, fixed in advance; every run is reported, none dropped.
  - Loss: mean squared error, float64, CPU.

Recorded per run: loss curve (train MSE after every step), final train / test RMSE,
final gradient norm, wall time, NaN flag, and how many hidden values leave the grid
range [-1, 1] at the end of training.

Run from the repository root:
    python code/experiments/00-foundation/stepC_toy_example.py
"""

import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "src"))
from bspline import extend_grid  # noqa: E402
from kan import flatten, init_kan, kan_forward, num_params  # noqa: E402

OUT = ROOT / "results" / "00-foundation" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

DTYPE = torch.float64
K = 3
GS = [3, 5, 10, 20]
WIDTHS = {"[2,5,1]": [2, 5, 1], "[2,1,1]": [2, 1, 1]}
SEEDS = list(range(10))
DATA_SEED = 0
NUM_STEPS = 200
LBFGS_KW = dict(lr=1.0, max_iter=20, history_size=10, line_search_fn="strong_wolfe",
                tolerance_grad=1e-32, tolerance_change=1e-32)
torch.set_num_threads(1)   # deterministic and comparable timings


def target(X):
    return torch.exp(torch.sin(math.pi * X[:, :1]) + X[:, 1:] ** 2)


gen = torch.Generator().manual_seed(DATA_SEED)
X_train = torch.rand(1000, 2, generator=gen, dtype=DTYPE) * 2 - 1
X_test = torch.rand(1000, 2, generator=gen, dtype=DTYPE) * 2 - 1
Y_train, Y_test = target(X_train), target(X_test)


def train_one(widths, G, seed):
    t = extend_grid(G, K, -1.0, 1.0, DTYPE)
    layers = init_kan(widths, G, K, seed=seed)
    params = [p.requires_grad_(True) for layer in layers for p in layer.values()]
    opt = torch.optim.LBFGS(params, **LBFGS_KW)

    def closure():
        opt.zero_grad()
        loss = ((kan_forward(X_train, layers, t, K) - Y_train) ** 2).mean()
        loss.backward()
        return loss

    curve = []
    t0 = time.perf_counter()
    for _ in range(NUM_STEPS):
        opt.step(closure)
        with torch.no_grad():
            curve.append(((kan_forward(X_train, layers, t, K) - Y_train) ** 2).mean().item())
    wall = time.perf_counter() - t0

    loss = ((kan_forward(X_train, layers, t, K) - Y_train) ** 2).mean()
    grads = torch.autograd.grad(loss, params)
    grad_norm = torch.sqrt(sum((g ** 2).sum() for g in grads)).item()
    with torch.no_grad():
        pred_tr, hidden = kan_forward(X_train, layers, t, K, return_hidden=True)
        pred_te = kan_forward(X_test, layers, t, K)
        h = hidden[1]                                     # values entering layer 2
        out_of_grid = ((h < -1) | (h > 1))
    return {
        "arch": str(widths).replace(" ", ""), "G": G, "k": K, "seed": seed,
        "num_params": num_params(layers),
        "train_rmse": torch.sqrt(((pred_tr - Y_train) ** 2).mean()).item(),
        "test_rmse": torch.sqrt(((pred_te - Y_test) ** 2).mean()).item(),
        "final_grad_norm": grad_norm,
        "any_nan": bool(any(math.isnan(v) for v in curve)),
        "hidden_out_of_grid_fraction": out_of_grid.double().mean().item(),
        "hidden_min": h.min().item(), "hidden_max": h.max().item(),
        "wall_time_s": wall,
        "loss_curve": curve,
        "final_params": flatten([{k_: v.detach() for k_, v in layer.items()} for layer in layers]).tolist(),
    }


if __name__ == "__main__":
    # usage: python stepC_toy_example.py ARCH G [G ...]   e.g.  "[2,5,1]" 20 3
    # (one process per list of configurations, so runs can be split across CPU cores;
    #  each (arch, G) writes its own file, all 10 seeds inside)
    arch = sys.argv[1]
    gs = [int(g) for g in sys.argv[2:]] or GS
    env = {"torch": torch.__version__, "python": sys.version.split()[0], "dtype": str(DTYPE),
           "device": "cpu", "threads": 1, "data_seed": DATA_SEED, "seeds": SEEDS,
           "num_steps": NUM_STEPS, "lbfgs": LBFGS_KW, "k": K}
    for G in gs:
        runs = []
        for seed in SEEDS:
            r = train_one(WIDTHS[arch], G, seed)
            runs.append(r)
            print(f"{arch} G={G:2d} seed={seed}  train={r['train_rmse']:.3e}  test={r['test_rmse']:.3e}  "
                  f"|grad|={r['final_grad_norm']:.2e}  out-of-grid={r['hidden_out_of_grid_fraction']:.3f}  "
                  f"nan={r['any_nan']}  {r['wall_time_s']:.1f}s", flush=True)
            fname = f"stepC_{arch.strip('[]').replace(',', '-')}_G{G}.json"
            with open(OUT / fname, "w") as fh:          # rewritten after every seed
                json.dump({"env": env, "runs": runs}, fh)
