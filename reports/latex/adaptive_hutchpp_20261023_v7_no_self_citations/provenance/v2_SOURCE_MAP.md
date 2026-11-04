# Source map — integrated report notation v2 (22 October 2026)

Paths are relative to this source project unless described as original workspace origins.

## Edition and preservation

The immediate base is `adaptive_hutchpp_20261022_negative_u_integrated`, the preserved first October 22 integrated report. The October 19 framework and source records remain under `provenance/`. The first October 22 validation receipts remain under `provenance/v1_validation/`; they do not validate v2. Pre-update mutable documentation is saved under `provenance/living_records_before/`.

The 17 original result identifiers and the additional offline identity are retained. Their notation and exposition are normalized in v2; byte identity is deliberately not claimed for those edited blocks. `STATEMENT_CROSSWALK.md` maps their stable labels, and fresh semantic/notation checks are recorded separately. Experimental assets, source tables, historical proof packages and public Lean names/signatures are preserved. No figure generator is required by this revision.

## Mathematical and empirical sources

- One current register: `sections/notation_register.tex`; readable historical/Lean correspondence: `NOTATION_REGISTER.md`.
- Continuous estimator-to-policy argument: `sections/mathematical_chain.tex`. Its separately dated background source stays in `evidence/mathematical_chain_20261021/`.
- All-pairs, baseline norm and scalar-range proofs: `sections/delta_bounds.tex`; original source note and usefulness audit in `evidence/delta_upper_bound_20261021/`.
- Candidate-sensitive endpoint and actual selected-policy results: `sections/negative_u.tex`; checked source/audit records in `evidence/negative_u_lean_20261021_v1/` and the unchanged `evidence/Negative_U_Detailed_Result_Archive_20261022.zip`.
- Older known-prior and history interfaces: their dated evidence packages and `STATEMENT_LEAN_FIDELITY.md` / `.csv`. Their historical scope remains separate from the new fixed-model endpoint.
- Fixed-allocation tables: `evidence/allocation_v1/`. Later checking/affordability sources retain their dated evidence subfolders. The full raw checkpoints stay at preserved workspace origins; cited tables and reports are portable.
- Related work: `sections/related_work.tex`, `references.bib`, the preserved primary-source audit and `evidence/allocation_literature_pitch_20261021/`.

`CLAIM_TO_SOURCE.md` / `.csv` retain claim IDs, evidence and scope. New prose uses the report notation; historical source notation is translated explicitly rather than silently edited. `NOTATION_ERRATA_20261022.md` explains the old pages 7–8 duplication, affected records and the distinction between compilation, mathematical fidelity and editorial review.

The existing `validation/evidence_literature_audit.json` is a dated carried-forward evidence audit, not a newly run experiment. This edition's final validation record identifies which checks were rerun and which historical receipts were reused. No absolute workspace path is needed to typeset the report; original paths inside receipts are provenance.

## Unchanged figure mapping

Figure mapping:
- figures/floor_budget_map_v3.pdf → figure_sources/floor_budget_map_v3_source.csv
- figures/figure1_energy_decomposition.pdf → figure_sources/phase4/figure1_energy_decomposition_curves.csv
- figures/figure2_actual_and_fixed_basis.pdf → figure_sources/phase4/figure2_actual_and_fixed_basis_counterfactual_cap_optima.csv, figure_sources/phase4/figure2_actual_and_fixed_basis_fixed_basis.csv, figure_sources/phase4/figure2_actual_and_fixed_basis_fixed_q_effects.csv, figure_sources/phase4/figure2_actual_and_fixed_basis_risk_curves.csv
- figures/figure3_spectral_indicators.pdf → figure_sources/phase4/figure3_spectral_indicators_all_cases.csv
- figures/figure4_frozen_validation.pdf → figure_sources/phase4/figure4_frozen_validation_cases.csv, figure_sources/phase4/figure4_frozen_validation_confusion.csv, figure_sources/phase4/figure4_frozen_validation_proxy_excess_errors.csv
- figures/figure5_query_budget_tradeoff.pdf → figure_sources/phase4/figure5_query_budget_tradeoff_budget_trajectory.csv, figure_sources/phase4/figure5_query_budget_tradeoff_display_pairs.csv, figure_sources/phase4/figure5_query_budget_tradeoff_outside_pairs.csv

Original October 19 manifest: provenance/INTEGRATED_SOURCE_MANIFEST.json. Current portable input manifest: PORTABLE_MANIFEST.json.
