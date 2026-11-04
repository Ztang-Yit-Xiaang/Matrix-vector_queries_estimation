# Adaptive Hutch++ — concise edition v6: U_sep assumptions (23 October 2026)

Author: Yit Xiaang Ztang. Faculty advisor: Prof. Swati Padmanabhan.

The main report remains15pages and the technical supplement35pages, with normal11-point text and one-inch margins. This focused edition distinguishes the assumptions of U_sep from coverage, instance-specific detection and independently calculated paid-policy MSE. It clarifies sufficient cached reconstruction, original/paid counts, strong5D geometry, precise coverage rounding and remaining formal boundaries. No result, experiment or theorem is added.

## Edit and compile

Build locally from this directory:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
```

All typesetting inputs are local; no network, figure regeneration or research run is needed.

- concise/: active main report. The full U_sep proof is outlined here and retained in supplement Section8.
- supplement_sections/: full technical derivations, including the17stable legacy results. Only negative_u.tex wording changes in this edition; all four of its proof bodies remain byte-identical.
- sections/, figures/, figure_sources/, existing evidence/: preserved detailed historical material, assets and source tables.
- USEP_CONDITION_SCOPE.md and STATEMENT_LEAN_FIDELITY.md/.csv: exact verification scope outside the PDFs. No new Lean build or end-to-end procedure claim.
- CLAIM_TO_SOURCE.md/.csv, STATEMENT_CROSSWALK.md and NOTATION_REGISTER.md: current locations and notation; all56claim IDs and168compiled labels preserved.
- evidence/usep_conditions_20261023/: unchanged mandatory condition audit, checks and checked outcome.
- validation/: this edition's deterministic/source/compile/render checks; provenance/v5_records/ and provenance/v5_validation/: historical receipts, not validation of this edition.

The numerical section, average-case allocation discussion, references and all figures are unchanged. Earlier editions and research/proof data are preserved. General history/procedure transport, adaptive/repeated comparisons, numerical execution, broad moderate-improvement power and affordability remain open. Pilots are descriptive, not empirical coverage or population guarantees.
