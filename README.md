# Symmetry and Identifiability of Spline Kolmogorov–Arnold Networks

**Jie Song**

<!-- Links (paper, proofs, project site) to be added when the preprint is released. -->

> Working title. Independent research; work in progress.

## Abstract

<!-- To be written when the main results are in. -->

A trained Kolmogorov–Arnold Network (KAN) can be converted into a symbolic formula, but
retraining with a different random seed or grid often yields a different formula. This study asks
to what extent this non-uniqueness comes from symmetries of the parameterization — exact
symmetries, and approximate ones left after a fixed grid breaks continuous reparametrizations — and
how different parameterizations of the same function can be told apart from genuinely different
functions.

## Main Results

The study has four stages. Only the first has results so far.

| Stage | Content | Status |
|---|---|---|
| Foundation | From-scratch fixed-grid B-spline KAN; coefficient gradient and Hessian of one edge (Derivation I); 1D fitting; toy example; least-squares refit ablation on a fixed core interval; hidden-value diagnostic | Baseline results (Linux cloud environment); re-run on a second machine pending |
| Layer 1 — exact symmetries | Constant redistribution, scaling of `(c, w_s)`, hidden-node permutation; Hessian null space | Not started |
| Layer 2 — approximate symmetries | Grid-induced breaking of affine reparametrizations; small Hessian eigenvalues | Not started |
| Layer 3 — symbolic extraction | Formula differences across seeds | Not started |

Foundation findings (details and every number in [`results/00-foundation/`](results/00-foundation)):

- The coefficient gradient and Hessian of a single edge with fixed knots, `w_b`, `w_s` agree with
  automatic differentiation and finite differences; central differences are exact up to round-off
  because the loss is quadratic in the coefficients ([`proofs/`](proofs)).
- A basis function whose support contains no data gives a flat direction of the loss. This is
  induced by the data, not a symmetry of the parameterization.
- With all layers sharing the fixed core grid [-1, 1] and no grid update, the narrow network
  [2,1,1] on exp(sin(πx) + y²) is highly sensitive to initialization, while [2,5,1] is stable
  across 10 seeds. (The ideal hidden range of this target is [-1, 2].)
- Hidden values that leave the full support receive no spline gradient. This is associated with
  some [2,1,1] failures but is neither necessary nor sufficient for failure.
- Least-squares refits to a finer grid are exact (to round-off) only for nested refinement with all
  inputs inside the core grid.

Open items before Layer 1: a tolerance-based verifier with read-only references; a pre-registered
control of the layer-2 interval for [2,1,1]; a stationarity criterion fixed in advance;
rank/null-space reports with singular values and tolerances; the toy example xy with [2,2,1].

## Repository Structure

```
code/
  src/                        bspline.py (B-spline basis), kan.py (fixed-grid KAN)
  experiments/00-foundation/  experiment, diagnostic and verification scripts
results/
  00-foundation/              raw outputs (JSON/CSV/text), figures, logs, README with provenance
  01-exact-symmetries/ ...    (later stages)
proofs/                       Derivation I (.tex, .pdf) and its revision log
paper/                        paper source (in preparation)
literature-review/            reading notes
research-statement/           summary of motivation and contributions (in preparation)
```

## Installation

```bash
pip install -r requirements.txt
```

The results were produced with Python 3.13 and PyTorch 2.14 on CPU in float64; the exact versions
are recorded in each raw output file under `env`.

## Reproducing the Results

Run from the repository root, in this order:

```bash
python code/experiments/00-foundation/exp1_basis_and_gradcheck.py
python code/experiments/00-foundation/check_derivation1.py
python code/experiments/00-foundation/stepB_layer_checks.py
python code/experiments/00-foundation/exp2_1d_fitting.py
python code/experiments/00-foundation/stepC_toy_example.py "[2,5,1]" 3 5 10 20
python code/experiments/00-foundation/stepC_toy_example.py "[2,1,1]" 3 5 10 20
python code/experiments/00-foundation/stepD_grid_extension.py "[2,5,1]" 0 1 2
python code/experiments/00-foundation/stepD_grid_extension.py "[2,1,1]" 0 1 2
python code/experiments/00-foundation/analyze_stepC_D.py
python code/experiments/00-foundation/diag_refit_inside_outside.py
python code/experiments/00-foundation/diag_hidden_partition.py
python code/experiments/00-foundation/plot_hidden_partition.py
```

Note: `verify_foundation.py` re-runs several scripts in place and compares by exact equality, so
it overwrites reference outputs and fails in any environment other than the original one. Run it
only on a copy. A tolerance-based verifier is planned.

## Citation

```bibtex
@misc{song2026kansymmetry,
  author = {Song, Jie},
  title  = {Symmetry and Identifiability of Spline Kolmogorov--Arnold Networks},
  year   = {2026},
  note   = {Work in progress}
}
```

## License

<!-- To be decided before the repository is made public. -->
