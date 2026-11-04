# Adaptive Hutch++ — concise edition v5: average-case allocation (22 October 2026)

Author: Yit Xiaang Ztang. Faculty advisor: Prof. Swati Padmanabhan.

Start with the 15-page concise research report, built from `main.tex`. The separate 35-page `supplement.tex` contains complete supporting proofs and the 17 stable legacy result identifiers. Both use normal 11-point text and one-inch margins. This replaces the 63-page single-document v3 presentation with a focused argument and a separately readable technical reference.

## Build and edit

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
```

All typesetting inputs are local. No network, Python, figure regeneration or research run is needed to build either PDF.

- `concise/`: current main-report sections. Query accounting and conditional MSE lead directly to allocation, checking, confidence, acceptance and paid-policy MSE.
- `supplement_sections/`: complete supporting mathematical arguments. Additional source-note limitations retain their explicit information models.
- `sections/`: preserved full v3 scientific and companion-record sources. Long numerical narratives, detailed tables and all earlier figure definitions remain available here without being inserted again into the main report.
- `figures/`, `figure_sources/`, `evidence/`: preserved figure assets and source records. The added fresh fixed-allocation paragraph uses seven unchanged records from the already completed October 22 study; no new experiment or bootstrap was run.
- `CLAIM_TO_SOURCE.md/.csv`, `STATEMENT_CROSSWALK.md`, `NOTATION_REGISTER.md`: current claim, compiled-location and notation mappings.
- `STATEMENT_LEAN_FIDELITY.md/.csv`: exact historical formal-interface scope, outside both PDFs. No new Lean build or end-to-end verification claim.
- `validation/`: this edition's checks; `provenance/`: historical receipts and pre-update records. Old PASS statements do not validate this edition.

Earlier editions, experimental data, proof sources, public declarations and all historical figure assets are preserved. Coverage, useful acceptance and complete paid-policy benefit remain separate. Moderate-improvement power, general random-history transport, repeated selection and practical affordability remain open.

## Minimal average-case addition

`concise/average_allocation.tex` adds one page to the allocation discussion. `supplement_sections/average_allocation.tex` supplies the full mean-marginal and uniform-transfer proofs. The other main sections, all earlier result texts and all figures are unchanged. `AVERAGE_CASE_EVIDENCE.md` records the existing finite-scalar Lean scope and primary source correspondence outside the PDFs. No new experiment or proof build was run.
