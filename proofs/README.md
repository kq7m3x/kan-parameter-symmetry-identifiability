# Mathematical Proofs

Full derivations supporting the results in [`../paper/`](../paper). Written to be read standalone, and also pulled into the paper's appendix.

## Index

| Layer | Result | File | Status |
|---|---|---|---|
| 0 | Coefficient gradients for fixed knots (Derivation I) | [`derivation-1-coefficient-gradient.tex`](derivation-1-coefficient-gradient.tex) / [`.pdf`](derivation-1-coefficient-gradient.pdf); revision log [`derivation-1-changes.md`](derivation-1-changes.md) | draft |
| 1 | Exact symmetries of a fixed-grid spline KAN | — | 🚧 not started |
| 2 | Grid-induced breaking of affine reparametrization | — | 🚧 not started |

## Notes on writing proofs here

- Use `$...$` / `$$...$$` — GitHub renders LaTeX math natively in `.md` files.
- One result per file (e.g. `01-exact-symmetries.md`); keep this README as the index. Derivation I is in LaTeX because it reads its numbers from `results/00-foundation/raw/check_derivation1_macros.tex`.
- Classical results (e.g. B-spline properties from de Boor) are cited, not re-proved as new.
