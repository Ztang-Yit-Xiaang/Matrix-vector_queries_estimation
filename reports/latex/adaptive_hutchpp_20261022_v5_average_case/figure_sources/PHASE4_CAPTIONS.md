# Phase4 figure captions

## figure1_energy_decomposition

Matched d=512 double-Walsh, a=1.8, N=256 common sketch paths at each floor. Top: basis-dependent unweighted components. Bottom: independently evaluated residual energy and its three weighted components. Shading is mean ±1.96 observed-path MCSE, not simultaneous or unseen-tail assurance. Zero components are omitted from logarithmic axes without replacement. All observed ranks equal q; no optimization or budget denominator is represented in this energy-only figure.

Source data: `source_data/figure1_energy_decomposition_curves.csv`

## figure2_actual_and_fixed_basis

The same 256 sketch paths and one fixed d512 double-Walsh orientation are coupled across floors (a1.8,m96). Actual risks average per-path 2E/(m-q-r) before choosing widths. Fixed-basis curves evaluate the target matrix at a reference-floor basis of the same attempted q; they are offline counterfactuals, not production policies. Panel c reoptimizes each counterfactual mean curve and uses categorical floor spacing. Panel d holds q fixed; direct and basis terms add exactly, using reference eta0. Bands/error bars are pointwise paired/curve normal diagnostics; selected minima have same-sample optimism. Optimized comparisons additionally require the allocation term saved in optimized_floor_effects.csv.

Source data: `source_data/figure2_actual_and_fixed_basis_risk_curves.csv`, `source_data/figure2_actual_and_fixed_basis_fixed_basis.csv`, `source_data/figure2_actual_and_fixed_basis_counterfactual_cap_optima.csv`, `source_data/figure2_actual_and_fixed_basis_fixed_q_effects.csv`

## figure3_spectral_indicators

Discovery uses30 old d512/double-Walsh/rep0 matrices (210budget cases); validation uses the latest saved stages for40 new rotated matrices (280cases):36 atN512 and four targeted refinements atN2048, three independently seeded U blocks and ten common-S blocks. Budgets and floors are dependent repeated cases, not independent population draws. Eta0 has infinite crossing scale and is omitted only from panel a. Symlog axes display exact zero loss without an arbitrary floor. J_H is the capped-versus-unrestricted ratio for ideal top-eigenspace deflation averaged over Haar U, not the exact randomized-range risk or a proved bound. All point estimates, including uncertain 5%-boundary cases, remain visible.

Source data: `source_data/figure3_spectral_indicators_all_cases.csv`

## figure4_frozen_validation

No model is refit after the frozen prediction ledger. Primary rule: predict failure iff J_H>0.05. Truth is pass/fail only if full-curve paired-bootstrap and first-half-selected/fresh-half comparisons agree on the same side of5%; otherwise uncertain. Confusion bars exclude uncertain outcomes and the two coordinate structural-zero controls (14budget cases), whose relative losses are undefined. Latest precision is36matrices atN512/four atN2048; initial common-N512 metrics are separately saved. Counts are designed-grid budget cases with40fixed matrices/threeU blocks, not independent Bernoulli population trials. Uncalibrated excess-feature errors are source data, not a claim that J_H equals actual loss.

Source data: `source_data/figure4_frozen_validation_cases.csv`, `source_data/figure4_frozen_validation_confusion.csv`, `source_data/figure4_frozen_validation_proxy_excess_errors.csv`

## figure5_query_budget_tradeoff

Controlled d512/double-Walsh curves, N256 common paths. Width1 is the best capped width; width2 is the best width strictly outside the cap (panels a,b), not always the unrestricted optimum. Every observed rank equals q, permitting panel a energy/probe ratio factorization for the finite sample. Panel b divides both exact paired contributions by the same positive capped mean risk; their sum is the net risk change. The underlying additive identity remains valid with random ranks. Panel c compares capped and unrestricted mean-curve minima; labels are q_cap→q_star. These sample-selected diagnostics are supplemented by independently evaluated first-half-frozen widths in the source tables, not a population-optimality certificate.

Source data: `source_data/figure5_query_budget_tradeoff_outside_pairs.csv`, `source_data/figure5_query_budget_tradeoff_display_pairs.csv`, `source_data/figure5_query_budget_tradeoff_budget_trajectory.csv`
