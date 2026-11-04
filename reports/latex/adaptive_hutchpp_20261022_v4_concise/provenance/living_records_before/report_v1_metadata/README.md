# Adaptive Hutch++ — integrated negative-U edition (2026-10-22)

Author: Yit Xiaang Ztang. Faculty advisor: Prof. Swati Padmanabhan.

This new edition starts from the October 19 integrated report. It preserves the earlier editions and all experimental figures/data. The added material connects the query ledger to fresh-final conditional MSE, estimated risk differences, confidence endpoints, decisions, and complete paid-policy MSE.

The root `main.tex` is the report's entry point. Other TeX files under `evidence/` and `provenance/` are dated source snapshots, not alternative entry points for this report.

## Build

With an existing TeX Live / pdfLaTeX and BibTeX toolchain:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Or run pdfLaTeX, BibTeX, pdfLaTeX, pdfLaTeX from this directory. No Python, network access, figure regeneration, stochastic run or Lean build is needed to compile the report. All included graphics and numerical figure-source tables are local. The ZIP is tested after extraction into a separate directory.

## Reading and evidence

- `sections/notation_register.tex` fixes the notation.
- `sections/mathematical_chain.tex` gives the complete estimator-to-policy argument.
- `sections/delta_bounds.tex` proves the older all-pairs bounds and scalar-range alternative and explains their limits.
- `sections/negative_u.tex` proves fixed-model coverage and the separate favorable-case detection and paid-policy statements.
- `sections/formal_status.tex` maps exact public Lean declarations, assumptions and open interfaces.
- `sections/related_work.tex` and `sections/checking_development.tex` separate prior work, historical heuristics and saved development affordability.
- `STATEMENT_CROSSWALK.md` maps the 17 original results and the additional preserved offline identity to the new numbering.
- `CLAIM_TO_SOURCE.md` / `.csv` record claims, sources and scope.
- `validation/` contains deterministic checks and evidence, statement and formalization fidelity receipts.
- `SOURCE_MAP.md` and `INTEGRATION_NOTES.md` document the integration.

`evidence/Negative_U_Detailed_Result_Archive_20261022.zip` is an unchanged complete checked-result archive with pinned Lean sources/configuration and the original audit records. It is independently extractable; reproducing its Lean build requires its pinned toolchain/dependencies as described there. This report revision verifies source/audit fingerprints and imports the existing checked mathematics. It does not claim a new Lean build or an executable adaptive-algorithm verification.

Historical experiment checkpoints are not all duplicated; the report includes the cited source tables, reports and figure data, with relative-path mappings. Historical scripts are preserved as provenance and are not run during typesetting. No new experiment, bootstrap, oracle query or empirical coverage validation of the new endpoint was performed.

The fixed-model result does not settle a general measurable-history lift, moderate-improvement detection, repeated/adaptive selection, floating-point/QR execution or affordable certification of the saved development actions.
