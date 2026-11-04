# Adaptive Hutch++ — research edition v3 (22 October 2026)

Author: Yit Xiaang Ztang. Faculty advisor: Prof. Swati Padmanabhan.

This edition removes the internal formal-verification section (former Section 10), evidence-source catalog and provenance appendix from the reader-facing PDF. It presents the mathematics and numerical evidence directly, with shorter numerical explanations and captions. The scientific checking experiments remain; software/test/build bookkeeping stays in supporting records.

The immediate base is the preserved notation-v2 edition. Earlier editions, raw data, numerical tables, figures, proof packages and public Lean declarations remain unchanged. This is an editorial revision with no new experiment, bootstrap, matrix-vector query or Lean build.

## Build and edit

Extract the source archive and compile its root main.tex with:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

All report figures, bibliography and TeX inputs are local. No Python, network access or figure regeneration is needed for typesetting.

## Reader-facing content

- One notation register and the full query-cost → residual variance → final MSE → estimated risk difference → confidence bound → decision → paid-policy chain.
- Complete mathematical arguments and their assumptions. All 17 legacy result identifiers and the additional floor identity remain.
- Numerical evidence states the setup/comparator, main result and practical interpretation, with essential cohort, uncertainty and original-versus-paid qualifications.
- Fixed-model coverage, favorable-case detection and complete paid-policy results remain separate. Moderate-improvement power, random-history extensions and practical affordability remain open.

## Supporting records, excluded from the PDF

- sections/formal_status.tex and STATEMENT_LEAN_FIDELITY.md/.csv preserve the formalization/interface correspondence. They are not active PDF sections.
- sections/evidence_source_map.tex, sections/provenance.tex, SOURCE_MAP.md and CLAIM_TO_SOURCE.md/.csv preserve source and development details.
- NOTATION_REGISTER.md records current/historical symbol correspondence. NOTATION_ERRATA_20261022.md remains the dated v2 correction record.
- STATEMENT_CROSSWALK.md maps stable labels to the new compiled numbers/pages.
- validation/ contains this edition's receipts. provenance/v2_validation/ and v2_* metadata are historical v2 receipts, not validation of v3.
- evidence/ and provenance/evidence/ preserve source tables and study records. The unchanged complete proof archive remains evidence/Negative_U_Detailed_Result_Archive_20261022.zip.

The report does not use historical heuristic experiments as empirical coverage validation of the new bound. Supporting formal records retain the distinction between specified finite matrix/sign models and unproved general adaptive-procedure/execution extensions.
