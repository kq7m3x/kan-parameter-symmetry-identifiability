# Foundation results

All numbers in this folder are produced by the scripts in `code/experiments/00-foundation/`
and saved unedited. Figures and summaries are generated from the saved raw files by scripts,
never typed by hand. `raw/verification_report.txt` records the final checks (completeness,
reproducibility, independent recomputation).

Environment: CPU, float64. The PyTorch and Python versions are recorded in each JSON under `env`.
Current files: the baseline runs were produced in a Linux cloud environment (Python 3.13.16,
PyTorch 2.14.1); the hidden-partition diagnostic was computed later in a Linux environment
(Python 3.13.18, PyTorch 2.15.0). A re-run on the author's Windows machine is pending.

Terminology: *core grid* = [-1, 1]; *full support* = [tau_0, tau_{G+2k}) = [-1 - kh, 1 + kh),
h = 2/G, outside which every B-spline basis function is zero.

## Contents

| Item | Script | Raw output | Figures |
|---|---|---|---|
| Experiment I: basis properties, gradient check | `exp1_basis_and_gradcheck.py` | `raw/exp1_results.json`, `raw/exp1_stdout.txt` | `figures/exp1_basis_k1.png`, `figures/exp1_basis_k3.png` |
| Derivation I numerical checks | `check_derivation1.py` | `raw/check_derivation1.json`, `raw/check_derivation1_macros.tex` (read by `proofs/derivation-1-coefficient-gradient.tex`) | — |
| Step B: KAN layer checks | `stepB_layer_checks.py` | `raw/stepB_layer_checks.json` | — |
| Experiment II: 1D fitting | `exp2_1d_fitting.py` | `raw/exp2_results.json`, `raw/exp2_stdout.txt` | `figures/exp2_fitted_curves.png`, `figures/exp2_test_rmse_vs_G.png` |
| Step C: toy example, fixed grid | `stepC_toy_example.py` | `raw/stepC_<arch>_G<G>.json` (final parameters and loss curves included) | `figures/stepC_test_rmse_vs_G.png`, `figures/stepC_train_curves.png` |
| Step D: discrete least-squares refit ablation on a fixed core interval (not a reproduction of the grid extension of Liu et al., Fig. 2.3; file names kept) | `stepD_grid_extension.py` | `raw/stepD_<arch>_seed<s>.json` | `figures/stepD_grid_extension_curves.png` |
| Summary of C and D | `analyze_stepC_D.py` | `raw/stepC_D_summary.txt` | (the C and D figures) |
| Diagnostic: source of the step-D refit error (G = 10 -> 20 on the saved step-C networks; unit = group of edges sharing one input coordinate) | `diag_refit_inside_outside.py` | `raw/diag_refit_inside_outside.json`, `raw/diag_refit_inside_outside_stdout.txt` | — |
| Diagnostic: hidden values inside the core grid / outside the core grid but inside the full support / outside the full support, all 80 step-C runs, at initialization and at the end of training only (intermediate parameters were not saved) | `diag_hidden_partition.py`, `plot_hidden_partition.py` | `raw/hidden-partition/hidden_partition.json`, `.csv`, `hidden_partition_summary.txt` | `figures/hidden_outside_full_vs_test_rmse.png`, `figures/hidden_partition_init_vs_final.png` |
| Verification (original environment only; see limitations below) | `verify_foundation.py` | `raw/verification_report.txt` | — |

Logs of the long runs: `logs/`.

## Decisions and where they come from

| Setting | Value | Source |
|---|---|---|
| Knots | uniform on the data interval, k extra knots each side, G + k basis functions | Liu et al. Sec. 2.4; same as pykan `extend_grid` |
| Degree-0 convention | half-open [t_i, t_{i+1}) | de Boor; same as pykan `B_batch`. For k >= 1 the basis sums to 1 on the closed interval, including the right endpoint (checked in Exp. I) |
| Exp. II setting | w_b = 0, w_s = 1, only c trained; LS by QR and SVD; GD with step 1/lambda_max | — |
| Exp. II data | 128 uniform train, 128 random val (data seed 1234), 1001 test; G = 4, 8, 16; k = 3; GD seeds 0-2 | — |
| KAN initialization | w_s = 1, c ~ N(0, 0.1^2), w_b Xavier **uniform** | Liu et al. Sec. 2.2 ("paper-spec"); uniform vs normal not stated in the paper: our choice. Differs from pykan's code. |
| Toy data | x, y ~ U[-1, 1], 1000 train, 1000 test, data seed 0 | 1000 train: paper. Domain and test size: **not stated in the paper**; pykan `create_dataset` defaults, used as our assumption |
| Optimizer | `torch.optim.LBFGS`, lr 1, max_iter 20, history_size 10, strong Wolfe, tolerances 1e-32; 200 steps | LBFGS and 200 steps: paper. Other settings: our choice (history size, line search, tolerances follow the official pykan PDE tutorial) |
| Step C | [2,5,1] and [2,1,1], fixed G in {3, 5, 10, 20}, seeds 0-9 | our choice (2026-10-21) |
| Step D | G = 3 -> 5 -> 10 -> 20 -> 50, 200 steps per stage, seeds 0-2; refit on each edge's training inputs, `lstsq` (gelsd) | schedule truncated from the paper's (which continues to 1000); refit distribution: our choice (paper: "some distribution of x") |

## Deliberate departures from Liu et al.

- **Fixed grid.** The paper updates grids on the fly from activations (Sec. 2.2 (3)); this
  research keeps the grid fixed by design. All layers share the core grid [-1, 1]. Hidden values
  that leave it are recorded, not handled. For the toy target the ideal hidden value
  sin(pi x) + y^2 ranges over [-1, 2], so the [2,1,1] runs only support the statement that,
  in this setting, the results are highly sensitive to initialization.
- **No pykan.** Everything is implemented from scratch; pykan's initialization differs from the
  paper's text, and the paper's text is followed.
- Consequently the numbers of steps C and D are **not comparable** to Liu et al. Fig. 2.3.
- In step D the full support [-1 - 6/G, 1 + 6/G) shrinks as G grows, and 3 -> 5, 20 -> 50 are
  not nested refinements; loss jumps after a refit are expected.

## Corrections made during the work (kept for the record)

- An earlier statement that all basis functions vanish at x = hi under the half-open convention
  was wrong for k >= 1 on the extended grid; it holds only for k = 0. Corrected in code comments.
- The first version of the derivative check in `stepB_layer_checks.py` sampled the knot x = -0.6;
  for k = 1 the derivative jumps there and the central difference averages the two slopes.
  Points near knots are now reported separately (see the comment in the script).
- The first Exp. II run attributed one-off linear-algebra setup time to the first LS fit;
  a warm-up call was added before timing.
- The diagnostic script started from the hypothesis that the step-D refit error sits only on
  inputs outside [-1, 1]. The data refuted the strong form: on edges that receive some
  out-of-range inputs, the error also appears on their in-range inputs (one least-squares fit
  covers both); edges whose inputs are all in range are refit exactly. See its stdout file.
- The threshold 0.05 used to count "successful" [2,1,1] seeds in `stepC_D_summary.txt` was
  chosen after seeing the results, for description only.
- The refit diagnostic counts groups (arch, seed, layer, input coordinate), not single edges;
  its stdout says "edge inputs" for the same unit.
- The out-of-range measure `hidden_out_of_grid_fraction` in step C counts values outside the core
  grid only; values outside the full support are reported separately by `diag_hidden_partition.py`.
  Escape from the full support is associated with some [2,1,1] failures but is neither necessary
  nor sufficient for failure.

## Known limitations of the verifier

`verify_foundation.py` checks V2 and V5 by exact equality of the saved records, including the
recorded library version, so they fail in any other environment even when numbers agree within
round-off; V2 also re-runs scripts in place and overwrites the reference outputs. A tolerance-based
verifier with read-only references is planned before the next stage.
