# Source map — integrated negative-U edition (2026-10-22)

All paths below are relative to this source project unless explicitly described as original workspace origins.

## Preserved framework and empirical evidence

The immediate base is the October 19 integrated report. Its source map and documentation are preserved as provenance/oct19_SOURCE_MAP.md, oct19_README.md and oct19_INTEGRATION_NOTES.md. Its legacy section snapshot is under provenance/oct19_legacy_sections/.

All 17 original result statements/proofs and the additional offline identity/proof are byte-identical. Narrow definition, checking-notation and continuation bridges are documented in validation/delta_fidelity.json. Exact old/new numbering and pages are in STATEMENT_CROSSWALK.md. All 40 original figure assets, numerical source files and figure scripts match validation/HISTORICAL_ASSET_HASHES.json. No figure generator was run.

The V1–V4 reports remain under provenance/evidence/. Fixed-allocation source tables are under evidence/allocation_v1/. Later checking and affordability tables are in their dated subfolders under evidence/. Full production checkpoints remain preserved at their original workspace origins; the ZIP includes the inspected tables and reports, not a new experiment.

## Mathematical continuation and verification

- Canonical chain: sections/notation_register.tex and sections/mathematical_chain.tex; dated background companion in evidence/mathematical_chain_20261021/.
- All-pairs / norm / scalar-range arguments: sections/delta_bounds.tex; source note and usefulness audit in evidence/delta_upper_bound_20261021/.
- Negative endpoint and actual selected-policy results: sections/negative_u.tex; authoritative proof/audit records and source snapshots in evidence/negative_u_lean_20261021_v1/.
- Complete independently usable checked-result archive: evidence/Negative_U_Detailed_Result_Archive_20261022.zip, copied byte-for-byte from the preserved archive.
- Older known-prior and history audit records: dated matrix_certificate_lean and history_certificate packages under evidence/ (exact original names in the fidelity receipt).
- Exact public declaration / assumption / status mapping: report formal-status table and STATEMENT_LEAN_FIDELITY.md; signatures in the corresponding evidence packages.
- Focused literature: sections/related_work.tex, references.bib, primary URLs/theorem locations in validation/evidence_literature_audit.json; allocation review in evidence/allocation_literature_pitch_20261021/.

CLAIM_TO_SOURCE.csv and .md map claims and scope. validation/evidence_literature_audit.json gives original-to-portable paths, SHA-256 hashes and table readback. No absolute workspace path is needed to typeset the report. Historical receipts retain original paths as provenance, not runtime dependencies.

## Unchanged figure mapping

Figure mapping:
- figures/floor_budget_map_v3.pdf → figure_sources/floor_budget_map_v3_source.csv
- figures/figure1_energy_decomposition.pdf → figure_sources/phase4/figure1_energy_decomposition_curves.csv
- figures/figure2_actual_and_fixed_basis.pdf → figure_sources/phase4/figure2_actual_and_fixed_basis_counterfactual_cap_optima.csv, figure_sources/phase4/figure2_actual_and_fixed_basis_fixed_basis.csv, figure_sources/phase4/figure2_actual_and_fixed_basis_fixed_q_effects.csv, figure_sources/phase4/figure2_actual_and_fixed_basis_risk_curves.csv
- figures/figure3_spectral_indicators.pdf → figure_sources/phase4/figure3_spectral_indicators_all_cases.csv
- figures/figure4_frozen_validation.pdf → figure_sources/phase4/figure4_frozen_validation_cases.csv, figure_sources/phase4/figure4_frozen_validation_confusion.csv, figure_sources/phase4/figure4_frozen_validation_proxy_excess_errors.csv
- figures/figure5_query_budget_tradeoff.pdf → figure_sources/phase4/figure5_query_budget_tradeoff_budget_trajectory.csv, figure_sources/phase4/figure5_query_budget_tradeoff_display_pairs.csv, figure_sources/phase4/figure5_query_budget_tradeoff_outside_pairs.csv

Original October 19 manifest: provenance/INTEGRATED_SOURCE_MANIFEST.json. Current portable input manifest: PORTABLE_MANIFEST.json.
