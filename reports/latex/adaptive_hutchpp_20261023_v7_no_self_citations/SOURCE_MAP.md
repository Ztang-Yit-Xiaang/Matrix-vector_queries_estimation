# Source map — condition-clarified edition v7

Paths are relative to the portable source root.

| Content | Current input | Preserved origin |
|---|---|---|
| Main setup/allocation/capture | concise/setup_allocation.tex | sections/preliminaries.tex, allocation.tex, capture.tex |
| Main risk comparison/endpoints/policy | concise/risk_bounds.tex | sections/certification.tex, confidence.tex, delta_bounds.tex, negative_u.tex |
| Main numerical findings | concise/numerical_evidence.tex | sections/experiments.tex, checking_development.tex, offline_allocation.tex; evidence source tables |
| Main related work/open questions | concise/context_conclusion.tex | sections/related_work.tex and discussion.tex; references.bib |
| Full technical proofs | supplement.tex and supplement_sections/ | preserved v3 scientific sections and Delta source note |
| Later fresh allocation paragraph | evidence/fixed_allocation_fresh_validation_20261022_v1/ | completed results/fixed_allocation_fresh_validation_20261022_v1 study; SOURCE_METADATA.json hashes |
| Current/historical notation | NOTATION_REGISTER.md | preserved notation register and exact formal spellings |
| Formal scope | STATEMENT_LEAN_FIDELITY.md/.csv | existing checked signature packages in evidence/; no new build |

The current 56 claim identifiers are preserved: 49 original claims, one fresh fixed-allocation comparison and six average-case rows. U_sep scope fields are clarified without adding or strengthening claims. Current records distinguish a main summary, a compiled supplement proof and a preserved uncompiled detailed study passage. No historical heuristic study is relabeled as empirical coverage validation of the new endpoint.

All v3 source files are protected by provenance/v3_source_sha256.json, with historical metadata/validation receipts under provenance/v3_records/ and provenance/v3_validation/. Earlier versions are not overwritten. All figure assets remain; only the capture-failure and certification-cost figures are selected for the main report.

## Unchanged figure mapping

Figure mapping:
- figures/floor_budget_map_v3.pdf → figure_sources/floor_budget_map_v3_source.csv
- figures/figure1_energy_decomposition.pdf → figure_sources/phase4/figure1_energy_decomposition_curves.csv
- figures/figure2_actual_and_fixed_basis.pdf → figure_sources/phase4/figure2_actual_and_fixed_basis_counterfactual_cap_optima.csv, figure_sources/phase4/figure2_actual_and_fixed_basis_fixed_basis.csv, figure_sources/phase4/figure2_actual_and_fixed_basis_fixed_q_effects.csv, figure_sources/phase4/figure2_actual_and_fixed_basis_risk_curves.csv
- figures/figure3_spectral_indicators.pdf → figure_sources/phase4/figure3_spectral_indicators_all_cases.csv
- figures/figure4_frozen_validation.pdf → figure_sources/phase4/figure4_frozen_validation_cases.csv, figure_sources/phase4/figure4_frozen_validation_confusion.csv, figure_sources/phase4/figure4_frozen_validation_proxy_excess_errors.csv
- figures/figure5_query_budget_tradeoff.pdf → figure_sources/phase4/figure5_query_budget_tradeoff_budget_trajectory.csv, figure_sources/phase4/figure5_query_budget_tradeoff_display_pairs.csv, figure_sources/phase4/figure5_query_budget_tradeoff_outside_pairs.csv

Original October 19 manifest: provenance/INTEGRATED_SOURCE_MANIFEST.json. Current portable input manifest: PORTABLE_MANIFEST.json.

## Average-case addition

- Main: concise/average_allocation.tex; supplementary statements/proofs: supplement_sections/average_allocation.tex.
- Portable original source package, actual AllocationAverage.lean and two primary CSVs: evidence/allocation_average_case_20261022_v1/. SOURCE_METADATA.json records paths, exact hashes and sizes.
- Formal-scope and numerical-rounding explanation: AVERAGE_CASE_EVIDENCE.md; independent exact-decimal reconstruction: provenance/v5_validation/average_case_source_check.json.
- Protected previous edition: provenance/v4_source_sha256.json, provenance/v4_records/ and provenance/v4_validation/. Old receipts remain historical.

## Focused U_sep clarification

Current inputs: concise/setup_allocation.tex, concise/risk_bounds.tex and concise/context_conclusion.tex; detailed assumptions and unchanged proof chain: supplement_sections/negative_u.tex. Audited sources: evidence/usep_conditions_20261023/usep_full_conditions_audit_20261023_v1/FULL_CONDITION_CHECK.txt and evidence/usep_conditions_20261023/negative_u_lean_20261021_v1/OUTCOME.md. USEP_CONDITION_SCOPE.md records exact verification boundaries. The main proof is an outline; the full supporting proof remains in supplement Section 8. Previous v5 records and validation receipts are historical under provenance/v5_records/ and provenance/v5_validation/.

## Bibliography-only revision, 23 October 2026

Self/project-record citations are removed from both PDFs and the active bibliography. Internal evidence/source mappings and historical source records remain for traceability; external references, assumptions, mathematics and formal-verification scope are unchanged. Prior released-edition records are preserved in provenance/v6_records/.
