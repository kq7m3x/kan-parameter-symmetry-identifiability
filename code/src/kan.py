"""Fixed-grid B-spline KAN written as plain functions over plain tensors.

Only the spline degree k and the number of grid intervals G are settings. Everything else in
pykan (grid updates, symbolic branch, node/subnode affine parameters, pruning, regularization,
multiplication nodes) is deliberately absent.

Edge function (Liu et al. eq. 2.10, 2.11):
    phi_{j,i}(x) = w_b[j,i] * silu(x) + w_s[j,i] * sum_r c[j,i,r] * B_r(x)
Layer:
    x_out[:, j] = sum_i phi_{j,i}(x_in[:, i])

A layer is a dict of three tensors: c (out, in, G+k), w_b (out, in), w_s (out, in).
All layers share one fixed knot vector t on [lo, hi].

Initialization "paper-spec" (Liu et al. Sec. 2.2): w_s = 1, c ~ N(0, 0.1^2), w_b Xavier.
The paper does not say whether Xavier is uniform or normal; this code uses the uniform
variant U(-a, a), a = sqrt(6 / (fan_in + fan_out)), and records that choice.
"""

import math

import torch
import torch.nn.functional as F

from bspline import bspline_basis, extend_grid


def init_layer(in_dim, out_dim, G, k, generator, sigma_c=0.1, dtype=torch.float64):
    a = math.sqrt(6.0 / (in_dim + out_dim))
    return {
        "c": sigma_c * torch.randn(out_dim, in_dim, G + k, generator=generator, dtype=dtype),
        "w_b": (torch.rand(out_dim, in_dim, generator=generator, dtype=dtype) * 2 - 1) * a,
        "w_s": torch.ones(out_dim, in_dim, dtype=dtype),
    }


def init_kan(widths, G, k, seed, dtype=torch.float64):
    """widths like [2, 5, 1]. Returns a list of layer dicts."""
    generator = torch.Generator().manual_seed(seed)
    return [init_layer(widths[l], widths[l + 1], G, k, generator, dtype=dtype)
            for l in range(len(widths) - 1)]


def layer_forward(x, layer, t, k):
    """x: (batch, in) -> (batch, out)."""
    B = bspline_basis(x, t, k)                                     # (batch, in, G+k)
    spline = torch.einsum("bir,jir->bji", B, layer["c"])           # (batch, out, in)
    edges = layer["w_b"] * F.silu(x).unsqueeze(1) + layer["w_s"] * spline
    return edges.sum(dim=2)                                        # (batch, out)


def kan_forward(x, layers, t, k, return_hidden=False):
    hidden = [x]
    for layer in layers:
        x = layer_forward(x, layer, t, k)
        hidden.append(x)
    return (x, hidden) if return_hidden else x


def num_params(layers):
    return sum(v.numel() for layer in layers for v in layer.values())


def flatten(layers):
    """Concatenate all parameters into one vector (order: per layer c, w_b, w_s)."""
    return torch.cat([layer[name].reshape(-1) for layer in layers for name in ("c", "w_b", "w_s")])


def unflatten(vec, like):
    """Inverse of flatten, using the shapes of `like`."""
    out, i = [], 0
    for layer in like:
        new = {}
        for name in ("c", "w_b", "w_s"):
            n = layer[name].numel()
            new[name] = vec[i:i + n].reshape(layer[name].shape)
            i += n
        out.append(new)
    return out
