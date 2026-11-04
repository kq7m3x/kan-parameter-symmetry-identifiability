"""Step B checks for the KAN layer (code/src/kan.py).

(B1) shapes through a [2, 5, 1] network
(B2) with w_b = 0, a single edge equals an independently hand-computed cubic spline
     (closed-form uniform cubic B-spline, not the Cox-de Boor recursion)
(B3) torch.autograd.gradcheck (float64) of the loss w.r.t. all parameters, [2, 3, 1]
(B4) Derivation I, Proposition 5: hand-written backpropagation for coefficient gradients
     vs autograd, [2, 3, 1], k = 3 and k = 1
(B5) the B-spline derivative formula used in (B4) vs central differences

Run from the repository root:
    python code/experiments/00-foundation/stepB_layer_checks.py
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "src"))
from bspline import bspline_basis, bspline_basis_derivative, extend_grid  # noqa: E402
from kan import flatten, init_kan, kan_forward, unflatten  # noqa: E402

OUT = ROOT / "results" / "00-foundation" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
DTYPE = torch.float64
SEED = 0
torch.manual_seed(SEED)
results = {"env": {"torch": torch.__version__, "dtype": str(DTYPE), "seed": SEED}}

# ------------------------------------------------------------------ (B1) shapes
G, k = 5, 3
t = extend_grid(G, k, -1.0, 1.0, DTYPE)
layers = init_kan([2, 5, 1], G, k, seed=SEED)
x = torch.rand(7, 2, dtype=DTYPE) * 2 - 1
y_hat, hidden = kan_forward(x, layers, t, k, return_hidden=True)
results["B1_shapes"] = {
    "input": list(x.shape), "hidden": list(hidden[1].shape), "output": list(y_hat.shape),
    "c_shapes": [list(l["c"].shape) for l in layers],
    "w_shapes": [list(l["w_b"].shape) for l in layers],
}


# --------------------------------------------- (B2) w_b = 0 vs hand-computed spline
def cardinal_cubic(u):
    """Uniform cubic B-spline on [0, 4), closed form (classical)."""
    out = torch.zeros_like(u)
    m = (u >= 0) & (u < 1); out[m] = u[m] ** 3 / 6
    m = (u >= 1) & (u < 2); out[m] = (-3 * u[m] ** 3 + 12 * u[m] ** 2 - 12 * u[m] + 4) / 6
    m = (u >= 2) & (u < 3); out[m] = (3 * u[m] ** 3 - 24 * u[m] ** 2 + 60 * u[m] - 44) / 6
    m = (u >= 3) & (u < 4); out[m] = (4 - u[m]) ** 3 / 6
    return out


h = 2.0 / G
one_edge = init_kan([1, 1], G, k, seed=SEED)
one_edge[0]["w_b"] = torch.zeros(1, 1, dtype=DTYPE)
xs = torch.linspace(-1, 1, 1001, dtype=DTYPE)
layer_out = kan_forward(xs.unsqueeze(1), one_edge, t, k).squeeze(1)
c = one_edge[0]["c"][0, 0]
hand = sum(c[r] * cardinal_cubic((xs - t[r]) / h) for r in range(G + k))
results["B2_max_abs_diff_vs_closed_form"] = (layer_out - hand).abs().max().item()

# ----------------------------------------------------------- (B3) gradcheck
widths = [2, 3, 1]
small = init_kan(widths, G, k, seed=SEED)
xb = torch.rand(16, 2, dtype=DTYPE) * 2 - 1
yb = torch.exp(torch.sin(torch.pi * xb[:, :1]) + xb[:, 1:] ** 2)


def loss_of_vec(vec):
    return ((kan_forward(xb, unflatten(vec, small), t, k) - yb) ** 2).mean()


vec = flatten(small).clone().requires_grad_(True)
results["B3_gradcheck_passed"] = bool(torch.autograd.gradcheck(loss_of_vec, (vec,), eps=1e-6, atol=1e-8, rtol=1e-6))
results["B3_num_params"] = int(vec.numel())


# ---------------------------------- (B4) hand-written backprop vs autograd (Prop. 5)
def manual_coeff_grads(layers_, x_, y_, t_, k_):
    """Coefficient gradients of L = mean_n ||F(x_n) - y_n||^2 by the recursion in Prop. 5."""
    N = x_.shape[0]
    _, hid = kan_forward(x_, layers_, t_, k_, return_hidden=True)
    delta = 2 * (hid[-1] - y_)                                  # (N, n_L)
    grads = [None] * len(layers_)
    for l in reversed(range(len(layers_))):
        xl = hid[l]                                             # (N, n_l)
        B = bspline_basis(xl, t_, k_)                           # (N, n_l, M)
        # dl/dc[j,i,r] = delta_j * w_s[j,i] * B_r(x_i), averaged over samples
        grads[l] = torch.einsum("nj,ji,nir->jir", delta, layers_[l]["w_s"], B) / N
        if l > 0:
            dB = bspline_basis_derivative(xl, t_, k_)            # (N, n_l, M)
            dspline = torch.einsum("nir,jir->nji", dB, layers_[l]["c"])
            sig = torch.sigmoid(xl)
            dsilu = sig * (1 + xl * (1 - sig))                  # derivative of x * sigmoid(x)
            dphi = layers_[l]["w_b"] * dsilu.unsqueeze(1) + layers_[l]["w_s"] * dspline  # (N, out, in)
            delta = torch.einsum("nj,nji->ni", delta, dphi)
    return grads


b4 = {}
for kk in [3, 1]:
    tk = extend_grid(G, kk, -1.0, 1.0, DTYPE)
    net = init_kan(widths, G, kk, seed=SEED)
    manual = manual_coeff_grads(net, xb, yb, tk, kk)
    for layer in net:
        layer["c"].requires_grad_(True)
    ((kan_forward(xb, net, tk, kk) - yb) ** 2).mean().backward()
    b4[f"k={kk}"] = [(m - layer["c"].grad).abs().max().item() for m, layer in zip(manual, net)]
results["B4_manual_vs_autograd_max_abs_diff_per_layer"] = b4

# ------------------------------------------ (B5) derivative formula vs central differences
# Note: a first version used linspace(-0.97, 0.97, 389), which contains the knot x = -0.6;
# for k = 1 the derivative jumps there and the central difference averages the two slopes.
# Points within 1e-3 of a knot are now excluded from the comparison and reported separately.
xs_all = torch.linspace(-0.97, 0.97, 389, dtype=DTYPE)
eps = 1e-6
b5, b5_at_knots = {}, {}
for kk in [1, 2, 3]:
    tk = extend_grid(G, kk, -1.0, 1.0, DTYPE)
    near_knot = (xs_all.unsqueeze(1) - tk).abs().min(dim=1).values < 1e-3
    d_formula = bspline_basis_derivative(xs_all, tk, kk)
    d_fd = (bspline_basis(xs_all + eps, tk, kk) - bspline_basis(xs_all - eps, tk, kk)) / (2 * eps)
    diff = (d_formula - d_fd).abs().max(dim=1).values
    b5[f"k={kk}"] = diff[~near_knot].max().item()
    b5_at_knots[f"k={kk}"] = {"num_points_near_knots": int(near_knot.sum()),
                             "max_abs_diff_near_knots": diff[near_knot].max().item() if near_knot.any() else None}
results["B5_derivative_formula_vs_fd_max_abs_diff_away_from_knots"] = b5
results["B5_near_knots_expected_mismatch_for_k1"] = b5_at_knots

print(json.dumps(results, indent=2))
with open(OUT / "stepB_layer_checks.json", "w") as f:
    json.dump(results, f, indent=2)
