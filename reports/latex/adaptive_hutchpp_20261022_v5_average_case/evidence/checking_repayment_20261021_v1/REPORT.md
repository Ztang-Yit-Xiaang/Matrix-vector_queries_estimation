# When Hutch++ checking repays its query cost

Saved paths contain repayable headroom. **The frozen checking heuristic does not repay its cost across the complete main roster.** Its complete-policy sampled mean MSE is **1.48706 times plain 24%**, with **52.34% of sketch paths harmed** by the empirical 32-repetition comparison. Standard m/3 has ratio **0.874689** and ideal paid selection **1.1708**. The fresh q38-to-q39 negative controls give observable ratio **1.26776**, alongside the old exact saved multiplier 1.272727. These are designed synthetic-matrix results, not a confidence guarantee.

## The saved data screen finds headroom

The screen predefines q0=floor(0.24m+0.5), extensions q0+1, ceil((q0+floor(m/3))/2), and floor(m/3), seven budgets and checking counts 2/8/16. The primary count is 16. It reads paired nested saved residual energies and actual ranks; it performs no new matrix-vector queries. The following counts use only complete, conflict-free cells. A cell is one saved configuration, budget and candidate; overlapping budgets, shared orientations and repeated seeds do not make these independent matrix draws.

| candidate_rule | complete_cells | positive_baseline_cells | zero_baseline_cells | ideal_mean_repayable | cells_with_any_headroom |
| --- | --- | --- | --- | --- | --- |
| midpoint | 4582 | 4491 | 91 | 640 | 1022 |
| plus1 | 4590 | 4499 | 91 | 68 | 479 |
| standard | 4581 | 4490 | 91 | 685 | 949 |

One complete positive example is saved coordinate step rank 64, floor 0.01, dimension 512, matrix ID 479338c180b3ee28. At m256 the predefined q61-to-q73 extension with 16 checks has unchecked mean risk **0.0437873**, paid fallback **0.0624202**, paid candidate **0.000378672**, and ideal paid risk **0.000378672**. The ideal/unchecked ratio is **0.00864798** across 64 saved paths. This is an offline diagnostic, not an observable choice made with spectral truth. The old d500 q38-to-q39 and q38-to-q53 anchors remain negative on all 600 paths at all three checking counts. Old q46 has no saved path-level action in that table and is explicitly unavailable.

Every screened cell and all four risks are in `screen/configuration_candidate_summary.csv`; paired arrays, seeds, ranks and provenance are in `screen/pathwise/`. Coverage gaps, infeasible counts, zero baselines and duplicate conflicts remain explicit. Partial or missing paths are not negative findings. Summary counts exclude unresolved conflicting prefixes. Canonicalization removes copied checkpoints rather than treating refinements as independent replications. See `screen/SUMMARY.json`, `screen/coverage_gaps.csv` and `screen/COVERAGE.md` for the final coverage ledger.

## The independent experiment retains the full frozen roster

The freeze receipt precedes production. The main roster has 48 matrices: dimension 256, m96, ranks 8/20/23/24/28/32/40/64, floors 0.000001/0.01, and three independent orientations per cell. All proposals extend q23 to q32 with 8 checking probes. Nine independent negative-control matrices use d500, m160, ranks 5/15/30, floor 0.000001, q38-to-q39 and 16 checks. Every matrix has 64 range sketches and each sketch 32 independent checking/final repetitions: **57 matrices, 3,648 paths and 116,736 repetitions**, with no case removed or parameter retuned.

The selector takes only common checking quadratic forms and the frozen factor-two sample-variance thresholds. It accepts strictly below half the baseline variance estimate; otherwise it uses paid fallback. The exact-risk selector is separately labeled diagnostic. Actual sampled final estimates, independent of construction and checks, supply the primary squared errors. Common fresh final signs couple counterfactual methods for paired comparison; checking observations are never reused for final estimation.

## Complete policy MSE

MSE averages actual fresh-final squared errors over all repetitions, then equally over paths and matrices. Main and negative controls are reported separately because they use different dimensions and budgets. Ratios are ratios of means, not means or medians of pathwise ratios. The conditional columns below integrate fresh-final randomness using exact offline risks and average the saved checking decisions; they are diagnostic checks on Monte Carlo interpretation and never enter the observable selector.

| Cohort | Method | Sampled mean MSE | Ratio of means | Sampled path harm fraction | Offline conditional ratio | Offline conditional harm fraction |
| --- | --- | --- | --- | --- | --- | --- |
| main | plain24 | 0.317799 | 1 | 0 | 1 | 0 |
| main | standard_m3 | 0.277975 | 0.874689 | 0.382161 | 0.86389 | 0.380859 |
| main | observable_checking | 0.472587 | 1.48706 | 0.523438 | 1.45952 | 0.533529 |
| main | paid_fallback | 0.671836 | 2.11403 | 0.995443 | 2.08333 | 1 |
| main | ideal_paid_diagnostic | 0.37208 | 1.1708 | 0.45931 | 1.15184 | 0.514974 |
| negative_control | plain24 | 8.53922e-13 | 1 | 0 | 1 | 0 |
| negative_control | standard_m3 | 1.78494e-12 | 2.09028 | 1 | 2.09993 | 1 |
| negative_control | observable_checking | 1.08257e-12 | 1.26776 | 0.934028 | 1.27273 | 1 |
| negative_control | paid_fallback | 1.08257e-12 | 1.26776 | 0.934028 | 1.27273 | 1 |
| negative_control | ideal_paid_diagnostic | 1.08257e-12 | 1.26776 | 0.934028 | 1.27273 | 1 |

The complete saved bootstrap and matrix summaries are in `run/method_summary.csv` and `run/matrix_method_summary.csv`. Matrix-cluster bootstrap uncertainty describes variation across this designed roster. It does not turn selected ranks/floors into an iid population sample. The 64 sketches per matrix measure sketch variation conditional on a matrix; the 32 repeated checks share that sketch. Empirical path harm includes final-probe noise, so the separately labeled conditional harm fraction answers a different question.

| cohort | method | matrices | fraction_matrices_harmed | matrix_ratio_p10 | matrix_ratio_median | matrix_ratio_p90 | cluster_bootstrap95_low | cluster_bootstrap95_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | standard_m3 | 48 | 0.354167 | 9.11735e-12 | 0.237197 | 2.0968 | 0.586163 | 1.03882 |
| main | observable_checking | 48 | 0.479167 | 1.23785e-11 | 0.522255 | 2.1097 | 1.09394 | 1.71541 |
| main | paid_fallback | 48 | 1 | 2.01316 | 2.10785 | 2.2016 | 2.08416 | 2.14364 |
| main | ideal_paid_diagnostic | 48 | 0.458333 | 1.23785e-11 | 0.316935 | 2.07202 | 0.827698 | 1.38084 |
| negative_control | standard_m3 | 9 | 1 | 2.03396 | 2.07798 | 2.1495 | 2.06019 | 2.12316 |
| negative_control | observable_checking | 9 | 1 | 1.24761 | 1.26054 | 1.29657 | 1.25363 | 1.28467 |
| negative_control | paid_fallback | 9 | 1 | 1.24761 | 1.26054 | 1.29657 | 1.25328 | 1.28417 |
| negative_control | ideal_paid_diagnostic | 9 | 1 | 1.24761 | 1.26054 | 1.29657 | 1.25308 | 1.28451 |

Here matrix ratios average all 64 sketch paths and their 32 repetitions before comparing methods. The bootstrap interval concerns the cohort ratio of mean MSEs, while the p10/median/p90 columns describe variation among individual matrices. They are different summaries.

![Mean MSE ratios by rank and floor](figures/rank_floor_comparison.png)

The source table `tables/rank_floor_comparison.csv` retains every rank/floor cell and `tables/matrix_variation.csv` retains each orientation. The full matrix table separates orientation variation from repeated checking outcomes.

Observable checking has lower sampled mean MSE in 9 of the 16 predefined main rank/floor cells. Both rank 40 and rank 64 cells lose; near-width ranks 23/24/28/32 improve in this sampled roster. These descriptive cell findings retain all orientations and sketches. They do not replace the complete-roster result. The exact offline ideal-paid mean-risk ratio is 1.15184; because it exceeds one, no decision statistic or threshold can rescue aggregate repayment on this finite frozen path set with these same two paid actions and costs. Individual repayable paths and cells remain compatible with that negative aggregate diagnostic.

## Path distributions and rare failures

![Full pathwise empirical MSE distributions](figures/pathwise_ecdf.png)

| cohort | method | ratio_p01 | ratio_p10 | ratio_median | ratio_p90 | ratio_p99 | ratio_max | top_1pct_path_mse_share | top_5pct_path_mse_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | standard_m3 | 3.61759e-12 | 1.00476e-11 | 0.602509 | 2.26414 | 3.32872 | 4.62343 | 0.0979467 | 0.390308 |
| main | observable_checking | 4.91921e-12 | 1.37066e-11 | 1.19461 | 2.5211 | 3.41489 | 4.49138 | 0.0899423 | 0.366313 |
| main | paid_fallback | 1.14927 | 1.50255 | 2.10342 | 2.9021 | 3.75543 | 5.12552 | 0.0640199 | 0.264442 |
| main | ideal_paid_diagnostic | 4.91921e-12 | 1.37066e-11 | 0.819012 | 2.34381 | 3.25174 | 4.52888 | 0.0948047 | 0.38513 |
| negative_control | standard_m3 | 1.14729 | 1.5078 | 2.06911 | 2.94068 | 3.95197 | 4.82184 | 0.0190232 | 0.0787162 |
| negative_control | observable_checking | 0.887524 | 1.04239 | 1.26653 | 1.54679 | 1.82385 | 2.1788 | 0.0181821 | 0.0784479 |
| negative_control | paid_fallback | 0.887524 | 1.04239 | 1.26653 | 1.54679 | 1.82385 | 2.1788 | 0.0181821 | 0.0784479 |
| negative_control | ideal_paid_diagnostic | 0.887524 | 1.04239 | 1.26653 | 1.54679 | 1.82385 | 2.1788 | 0.0181821 | 0.0784479 |

The ECDF contains every sketch path and uses a logarithmic horizontal axis. Quantiles describe 32-repetition empirical path MSE ratios. Tail shares are the fraction of each method's total path MSE supplied by its worst 1% or 5% of paths. `tables/rare_path_failures.csv` identifies the ten largest-MSE paths for every method/cohort. `run/rare_failures.csv` identifies retained individual final-estimate failures. Such observed tails do not bound rarer unseen events.

| cohort | method | max_squared_error | top1pct_squared_error_contribution | top5pct_squared_error_contribution |
| --- | --- | --- | --- | --- |
| main | plain24 | 19.077 | 0.209575 | 0.533308 |
| main | standard_m3 | 27.7156 | 0.294103 | 0.70466 |
| main | observable_checking | 38.8075 | 0.281939 | 0.694424 |
| main | paid_fallback | 38.8075 | 0.205875 | 0.530572 |
| main | ideal_paid_diagnostic | 39.5207 | 0.29356 | 0.70591 |
| negative_control | plain24 | 1.33441e-11 | 0.0870732 | 0.282311 |
| negative_control | standard_m3 | 3.41303e-11 | 0.0881713 | 0.279157 |
| negative_control | observable_checking | 2.05746e-11 | 0.0866286 | 0.281864 |
| negative_control | paid_fallback | 2.05746e-11 | 0.0866286 | 0.281864 |
| negative_control | ideal_paid_diagnostic | 2.05746e-11 | 0.0866286 | 0.281864 |

This table concerns individual fresh-final squared errors, while the preceding tail shares concern path means. Ideal selection minimizes conditional risk before final errors are drawn; individual realized errors can still be larger.

## Decisions and cost decomposition

| cohort | repetitions | accept | reject | abstain | harmful_accepts_vs_paid_fallback_offline | accepts_without_original_repayment_offline | ideal_headroom_paths_offline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main | 98304 | 55148 | 5118 | 38038 | 522 | 8957 | 1490 |
| negative_control | 18432 | 0 | 3 | 18429 | 0 | 0 | 0 |

The offline harmful-acceptance columns compare a selected candidate with the paid fallback and with the original unchecked baseline respectively. They evaluate true conditional risks after decisions; they are not realized-error selection and are not controller inputs.

| cohort | method | sketch_queries | basis_queries | check_queries | final_queries | norm_information_queries | total_queries |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main | plain24 | 23 | 23 | 0 | 50 | 0 | 96 |
| main | standard_m3 | 32 | 32 | 0 | 32 | 0 | 96 |
| main | observable_checking | 32 | 32 | 8 | 24 | 0 | 96 |
| main | paid_fallback | 32 | 32 | 8 | 24 | 0 | 96 |
| main | ideal_paid_diagnostic | 32 | 32 | 8 | 24 | 0 | 96 |
| negative_control | plain24 | 38 | 38 | 0 | 84 | 0 | 160 |
| negative_control | standard_m3 | 53 | 53 | 0 | 54 | 0 | 160 |
| negative_control | observable_checking | 39 | 39 | 16 | 66 | 0 | 160 |
| negative_control | paid_fallback | 39 | 39 | 16 | 66 | 0 | 160 |
| negative_control | ideal_paid_diagnostic | 39 | 39 | 16 | 66 | 0 | 160 |

All ledgers total the same budget for each complete policy. In the full-rank main setting plain24 has 50 final probes, standard 32 and the paid methods 24. Fallback therefore multiplies conditional risk by 50/24=2.083333. The main paid candidate uses the same basis as standard but has32/24=1.333333 times its conditional risk. Checking can only earn its place through its choices across paths. The negative-control counts are 84/54/66. Physical simulation work shared between counterfactual methods is recorded separately in `run/physical_evaluator_ledger.csv`; it is not substituted for any method's standalone budget.

## What is required for repayment

Let v0 and va denote frozen single-probe variances, L0=m-q0-r0 and L=m-qa-ra-s. Original, fallback, candidate and ideal risks are v0/L0, v0/L, va/L and min(v0,va)/L. Positive-variance pathwise headroom requires va/v0<L/L0. If acceptance probability is p, complete-policy improvement requires p(v0-va)>v0(1-L/L0). Thus headroom and sufficiently frequent useful acceptance are separate requirements. For the main full-rank setting L/L0=0.48, so the heuristic's factor 0.5 does not itself enforce original-baseline repayment. Nested subspaces need not decrease the Rademacher off-diagonal variance.

The data establish finite, scoped empirical comparisons. They do not establish universal success, conditional-on-acceptance coverage, or an online confidence guarantee. All frozen cases remain in the aggregate, including unprofitable extensions and rare failures. A favorable rank cell cannot replace the whole-roster result.

## A norm bound certificate would be a separate method

No norm-bound certificate is implemented or tested here. A separate method would need a valid pre-checking finite M0 at least the baseline residual Frobenius norm, frozen nested actions, fresh iid common probes arranged in disjoint pairs and the theorem's positive paid denominators. Its acquisition budget b would reduce the final count to m-qa-ra-s-b; probabilistic priors need a separate failure allowance, and multiple comparisons need joint control. Hidden synthetic spectrum is not a free norm prior. The existing radius 8 theorem controls its stated joint acceptance-and-harm event; useful acceptance and repayment still need proof. Full equations and assumptions are in `METHOD_NOTES.md` and `AUDIT_MATH.md`.

## Reproducibility and preserved sources

`FROZEN_EXPERIMENT.json`, `matrix_roster.csv`, `seeds.csv` and `FREEZE_RECEIPT.json` record the full contract and seeds. `run/RUN_MANIFEST.json` records source hashes, versions and timing; `run/repetitions.csv.gz` contains every raw estimate, squared error, decision and seed. `run/path_summary.csv`, query ledgers, source tables and reviewed figures reconstruct the report. `VALIDATION_INDEPENDENT.json`, `VALIDATION_SCREEN_INDEPENDENT.json` and `AUDIT_MATH.md` document independent checks. The old checking experiment, v25 files, all 978 screened checkpoints and 21 manifests retain their fingerprints. This study writes only its new versioned directory and its entry in `UROP_TRACKER.md`.

The preservation audit also detected 11 Mathematical Chain files changed during the concurrent user-authorized notation revision in the separate chat “Formalize mathematics in Lean.” The paid-policy source `policy.tex` is unchanged. `PRESERVATION_AFTER.json` and `CONCURRENT_SOURCE_CHANGES.json` record this distinction; no concurrent work was reverted. This study did not edit any existing deck, report or experiment.

Run the existing numerical virtual environment with one BLAS thread. `screen_saved.py --output screen_reproduction` rebuilds the saved-data screen without new matrix queries. `run_independent.py --self-test` checks numerical/accounting identities. `reproduce.py --output independent_reproduction` reruns the unchanged frozen runner into a new directory containing its own run subdirectory. `build_report.py` reads canonical saved outputs only and rebuilds this report, source tables and figures. See `REPRODUCE.md` for complete commands. All paths are relative to this versioned study directory; use absolute script paths from another working directory.
