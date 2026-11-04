# Derivation I — revision log

Revisions of `derivation-1-coefficient-gradient.tex` (November 2026). The mathematics of
Propositions 1–5 is unchanged; the changes concern conditions, scope and wording.

| Location | Before | After | Reason |
|---|---|---|---|
| Remark after Proposition 3 | "When rank A < M the minimizers form an affine subspace c\* + ker A." | "Assume w_s ≠ 0. If rank A < M, then the set of minimizers is c\* + ker A … (If w_s = 0 … every c is a minimizer.)" | The statement fails for w_s = 0, where the loss does not depend on c. |
| Section 1 (Setting) | — | Terminology: core grid [lo, hi]; extended knots τ_0, …, τ_{G+2k}; full support [τ_0, τ_{G+2k}). | One set of terms throughout the study. |
| After each of Propositions 1–5 | — | A "Scope" line: what is fixed, what is variable, degenerate cases. | Make the range of validity explicit. |
| Remark on several layers | "central differences then have an O(h²) truncation error" | O(h²) only under an extra smoothness assumption (sufficient: locally Lipschitz second derivative, error ≤ Kh²/6); counterexample g(t) = (1 + max(t,0)²)², quotient h + h³/2. | The unconditional O(h²) claim is false. |
| Remark on the loss | — | `.mean()` divides by N·n_L; here n_L = 1. | Clarification of the factor 1/N. |
| Remark title | "hidden values outside the knot span" | "hidden values outside the full support" | Terminology. |
| Section 5, last sentence | "checked separately … once the KAN layer is implemented (step B)" | "checked separately in Step B: hand-written backpropagation versus autograd, and gradcheck on all parameters" | The layer is implemented and the check has been run. |

The bound Kh²/6 follows from Taylor's formula with integral remainder; it is new in this revision.
