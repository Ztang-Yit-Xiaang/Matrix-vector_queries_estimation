# Adaptive Hutch++ — notation revision v2 (22 October 2026)

Author: Yit Xiaang Ztang. Faculty advisor: Prof. Swati Padmanabhan.

This edition revises the October 22 integrated report after the user identified repeated notation on pages 7–8 and inconsistent aliases elsewhere. One register replaces the two overlapping introductions. The revision simplifies notation throughout the argument while retaining the stable identifiers, mathematical assumptions, proof content and existing empirical evidence. Earlier report editions, audited proof sources, public Lean declarations, figures and datasets remain preserved.

The root `main.tex` is the report entry point. TeX files under `evidence/` and `provenance/` are dated source snapshots, not alternative entry points.

## Build

With the existing TeX Live / pdfLaTeX and BibTeX toolchain:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Alternatively run pdfLaTeX, BibTeX, pdfLaTeX, pdfLaTeX. Typesetting needs no Python, network access, figure regeneration, stochastic experiment or Lean build. Included graphics and cited evidence tables use local paths. Final compilation, all-page review and extracted-source reproduction have separate receipts; a historical PASS is not a receipt for this edition.

## Reading and evidence

- `sections/notation_register.tex` is the single report register; `NOTATION_REGISTER.md` provides its readable correspondence to historical sources and Lean parameters.
- `sections/mathematical_chain.tex` connects the query ledger, residual trace, single-probe variance, independent-final MSE, risk estimate, confidence endpoint, decision and complete paid-policy MSE.
- `sections/delta_bounds.tex` retains the all-pairs/norm/scalar-range arguments and their limits. `sections/negative_u.tex` keeps coverage, favorable-case detection and complete paid-policy statements distinct.
- `sections/formal_status.tex` and `STATEMENT_LEAN_FIDELITY.md` / `.csv` map exact public declarations and their stated assumptions. Formal names and signature fields are unchanged.
- `STATEMENT_CROSSWALK.md` preserves all 17 legacy identifiers and the additional offline identity. Notation-normalized blocks are assessed for semantic fidelity, not advertised as byte-identical to the old prose.
- `CLAIM_TO_SOURCE.md` / `.csv`, `SOURCE_MAP.md` and `INTEGRATION_NOTES.md` map claims, evidence and the revision scope.
- `NOTATION_ERRATA_20261022.md` records the missed duplicate definitions and supersedes the old notation-consistency conclusion. Original validation receipts remain under `provenance/v1_validation/`.
- `validation/` contains this edition's checks. `provenance/living_records_before/` preserves mutable records before their dated pointer updates.

`evidence/Negative_U_Detailed_Result_Archive_20261022.zip` remains the unchanged checked-result archive with pinned sources/configuration and audit records. Its prior 15-module / 250-declaration audit is separate from editorial validation. Reproducing that audit needs its pinned toolchain and dependencies; this report revision does not claim a new Lean build or executable adaptive-algorithm verification.

Historical checkpoints are not all duplicated. The source package retains cited tables, reports and figure data with relative-path mappings. Historical heuristics did not test the new endpoint. No new experiment, bootstrap, oracle query or empirical coverage test is part of this notation revision.

General measurable-history transport of the new endpoint, moderate-improvement detection, repeated/adaptive selection, execution/rounding refinement and affordable saved-cohort use remain open.
