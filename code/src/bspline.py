"""B-spline basis on a fixed, uniformly spaced grid (Cox-de Boor recursion).

Conventions
-----------
- The data interval [lo, hi] is split into G equal pieces (G + 1 grid points
  t_0 = lo, ..., t_G = hi in the paper's indexing).
- k extra knots with the same spacing are added on each side (Liu et al. Sec. 2.4;
  same as pykan's extend_grid), so the knot vector has G + 2k + 1 entries and there
  are G + k basis functions of degree k.
- Degree-0 pieces are half-open: B_{i,0}(x) = 1 on [t_i, t_{i+1})  (same as pykan's B_batch
  and de Boor's right-continuous convention).
- Expected consequence (to be checked numerically, not assumed): for k >= 1 the basis sums
  to 1 on the closed interval [lo, hi], including x = hi, because hi is an interior knot of
  the extended knot vector. Outside [lo, hi] the sum is < 1; outside the extended knot span
  every basis function is 0.
"""

import torch


def extend_grid(G, k, lo=-1.0, hi=1.0, dtype=torch.float64):
    """Knot vector of length G + 2k + 1: uniform grid on [lo, hi] plus k knots on each side."""
    h = (hi - lo) / G
    idx = torch.arange(-k, G + k + 1, dtype=dtype)
    return lo + idx * h


def bspline_basis(x, t, k):
    """Evaluate all degree-k B-spline basis functions at x.

    x : tensor of any shape (...)
    t : (G + 2k + 1,) knot vector from extend_grid
    returns (..., G + k) tensor, last index r = B_{r,k}(x)
    """
    x = x.unsqueeze(-1)                                   # (..., 1)

    # degree 0: indicator of [t_i, t_{i+1}), one column per knot interval
    B = ((x >= t[:-1]) & (x < t[1:])).to(x.dtype)         # (..., G + 2k)

    # Cox-de Boor: each step lowers the number of columns by one
    for p in range(1, k + 1):
        left = (x - t[: -(p + 1)]) / (t[p:-1] - t[: -(p + 1)]) * B[..., :-1]
        right = (t[p + 1:] - x) / (t[p + 1:] - t[1:-p]) * B[..., 1:]
        B = left + right

    return B                                              # (..., G + k)


def bspline_basis_derivative(x, t, k):
    """d/dx of all degree-k basis functions (k >= 1), by the classical formula
        B'_{r,k}(x) = k [ B_{r,k-1}(x) / (t_{r+k} - t_r) - B_{r+1,k-1}(x) / (t_{r+k+1} - t_{r+1}) ].
    Used only as an independent check of backpropagation; verified against finite differences.
    returns (..., G + k)
    """
    B = bspline_basis(x, t, k - 1)                        # (..., G + k + 1)
    left = B[..., :-1] / (t[k:-1] - t[: -(k + 1)])
    right = B[..., 1:] / (t[k + 1:] - t[1:-k])
    return k * (left - right)


def edge_function(x, coeffs, t, k, w_b=0.0, w_s=1.0):
    """Single edge: phi(x) = w_b * silu(x) + w_s * sum_r c_r B_r(x)   (Liu et al., eq. 2.10)."""
    spline = bspline_basis(x, t, k) @ coeffs
    return w_b * torch.nn.functional.silu(x) + w_s * spline
