# Observable Hutch++ confidence policy development gate

**No independent production test was run because none of the 16 predefined alternatives has aggregate paid headroom.** The best complete alternative, q23→28 with eight checks, has ideal paid mean risk **1.116573 times unchecked 24%**, or **11.66% worse**, over all 48 previously inspected matrices and 3,072 sketch paths. Even a selector with exact risks cannot rescue the recorded aggregate at these costs. The audited norm certificate also has a separate deterministic nonacceptance limitation on this PSD grid. Both conclusions are scoped to the declared development cohort and methods, not all Hutch++ settings.

## The complete cohort and the stopping decision

All data from `results/checking_repayment_20261021_v1/` are development evidence. The declared screen retains the entire old main roster: d256, budget 96, ranks 8/20/23/24/28/32/40/64, floors 1e-6/.01, three orientations per cell and 64 sketches per matrix. Matrices have equal weight; each uses all 64 paths. The nine old d500/m160 negative-control matrices remain a separate stratum. There are no missing, infeasible or excluded alternative paths.

The prior main ideal-paid obstruction independently reconstructs to **1.151842152705289** for q23→32/s8; the old negative-control ratio remains 84/66. Candidate widths 24/26/28/32 and counts 8/12/16/24 were declared in `SCREEN_CONFIG.json` before replay. The exact original d×32 sketch streams were reused, with bitwise agreement for old q23/q32 action energies and ranks. All 49,152 alternative risk rows and 96-query hypothetical ledgers are saved. Physical development replay cost 196,608 matrix-vector products through MatVecOracle; no policy checking or final probes were physically run in this continuation.

![Aggregate paid headroom for the complete predefined grid](figures/aggregate_headroom_grid.png)

| qa | s | min_paid_final_probes | ratio_of_mean_fallback | ratio_of_mean_candidate | ratio_of_mean_ideal | headroom_paths |
| --- | --- | --- | --- | --- | --- | --- |
| 24 | 8 | 40 | 1.25 | 1.16502 | 1.16502 | 632 |
| 24 | 12 | 36 | 1.38889 | 1.29446 | 1.29446 | 589 |
| 24 | 16 | 32 | 1.5625 | 1.45627 | 1.45627 | 544 |
| 24 | 24 | 24 | 2.08333 | 1.9417 | 1.9417 | 463 |
| 26 | 8 | 36 | 1.38889 | 1.14017 | 1.14016 | 1512 |
| 26 | 12 | 32 | 1.5625 | 1.28269 | 1.28269 | 1109 |
| 26 | 16 | 28 | 1.78571 | 1.46593 | 1.46593 | 1091 |
| 26 | 24 | 20 | 2.5 | 2.0523 | 2.0523 | 658 |
| 28 | 8 | 32 | 1.5625 | 1.11658 | 1.11657 | 1518 |
| 28 | 12 | 28 | 1.78571 | 1.27609 | 1.27608 | 1502 |
| 28 | 16 | 24 | 2.08333 | 1.48877 | 1.48876 | 1479 |
| 28 | 24 | 16 | 3.125 | 2.23315 | 2.23315 | 1058 |
| 32 | 8 | 24 | 2.08333 | 1.15185 | 1.15184 | 1490 |
| 32 | 12 | 20 | 2.5 | 1.38222 | 1.38221 | 1469 |
| 32 | 16 | 16 | 3.125 | 1.72778 | 1.72776 | 1459 |
| 32 | 24 | 8 | 6.25 | 3.45556 | 3.45553 | 1393 |

These are ratios of mean conditional complete-policy risks, not mean or median pathwise ratios. The best case still has 1,518 improving paths and 1,554 harmed paths; favorable paths do not supply aggregate headroom. For each path, original risk is v0/L0 and ideal paid risk is min(v0,va)/L. Pointwise ideal paid risk lower-bounds every selector using these two paid actions. Its larger aggregate therefore blocks repayment for every such selector on this recorded cohort. Missing data would block this conclusion; here every alternative has all 3,072 paths. For a fixed candidate, ideal paid risk increases as more queries are spent on checking or additional information. Thus the negative eight-check result also rules out larger feasible checking counts for each of these four fixed candidates on this same cohort; it does not cover unscreened candidate widths or another matrix population.

Two separately labeled cost-only controls, q32 with two/four checks, have ideal ratios 0.921474/0.987293. They show that information cost matters. They do not pass the 95% norm-certificate gate: the proved norm-failure allowance cannot fall below its infimum (2/3)^s, already above 0.05 at both counts. This is a limitation of the proved allowance, not a lower bound on actual failure probability. The separate scalar-range certificate needs at least 12 checks for its 95% statement; the simpler five-check existence bound is nonnegative and cannot certify strict improvement. No favorable low-count diagnostic is relabeled as a calibrated policy.

`GATE_DECISION.json` records the stop. No independent test matrix, seed or outcome was generated; no production policy/roster was frozen after a failed gate. Expanding the grid or changing weights after seeing this negative result was not part of this run.

## The bound and its confidence allocation

For paired scalar forms Xa_i and X0_i use the all-pairs statistic `Dhat=var(Xa,ddof=1)/La-var(X0,ddof=1)/L0`, where La is the paid final count and L0 is the original unchecked final count. It is not the historical disjoint-pair average. Let `beta=14+2/(s-1)`, `B=max ||H0 g_i||²`, and `Mhat²=B/theta`. The norm bound is

`U=min(2 Mhat²/La, Dhat + 2 Mhat² sqrt((1-delta)/(s delta) * [beta(La^-2+L0^-2)+2/(La L0)]))`.

The declared conservative rule accepts only U<0; a zero upper bound abstains. The fixed-true-norm Cantelli event is intersected with the random norm-certificate event. On their intersection, replace the true norm by Mhat. A union bound gives failure at most `delta+[1-(1-theta)^2/3]^s`, even though both events use the same checks. Conditioning on the observed Mhat as though it were a supplied prior would not prove this statement.

| s | theta | delta_Delta | norm_failure_bound | total_failure_bound | coverage_lower_bound |
| --- | --- | --- | --- | --- | --- |
| 8 | 0.02 | 0.004 | 0.0456447 | 0.0496447 | 0.950355 |
| 12 | 0.125 | 0.02 | 0.0291352 | 0.0491352 | 0.950865 |
| 16 | 0.2 | 0.025 | 0.0215106 | 0.0465106 | 0.953489 |
| 24 | 0.3 | 0.025 | 0.0138439 | 0.0388439 | 0.961156 |

These allocations are valid per frozen comparison in exact real arithmetic. The note's (.2,.025) sixteen-check settings are invalid 95% calibration at s8. No multiple-candidate minimum, adaptive stopping or simultaneous guarantee is inferred from separate pointwise bounds. The separately proved scalar-range method would need its own policy label and failure allocation; it is not combined with the norm UCB here.

Cached AQ and the same AG provide `H0G=(I-Q0Q0ᵀ)[AG-(AQ0)(Q0ᵀG)]`. This requires the left residual projection and per-column squared norms. The certificate adds zero oracle calls beyond the s paid checks, while construction, every check and final probe still cost queries. It has no supplied norm prior or hidden spectral input. Source proofs and independent qualifications are in `BOUND_AUDIT.md`; implementation/toy checks are in `certificate.py` and its validation files.

## Why this norm formula cannot accept on this grid

For PSD H0 and Rademacher probes, `0<=X0_i<=sqrt(d B)`. Thus `vhat0<=s d B/[4(s-1)]`. Candidate sample variance is nonnegative. With `c=s d/[4(s-1)]` and radius coefficient K such that radius=K B, the two UCB branches are bounded below by `2B/(theta La)` and `(K-c/L0)B`. The audited coefficients using every actual rank-aware paid count in the grid have K-c/L0>0. Therefore U>0 when B>0 and U=0 when B=0: strict-negative acceptance is impossible for every transcript in this declared class. This argument does not reconstruct missing norm values and does not require a favorable random sample. It is a looseness result for this formula, calibration, dimensions and counts.

The same conclusion does not cover every possible norm calibration, other dimensions/budgets or the separate scalar-range formula. All tested calibrations were declared before any certificate observations; none was tuned to acceptance outcomes.

## Transcript availability and the six-method anchor

The previous raw files retain scalar sample variances, decisions, final estimates, risks, seeds and generator metadata. They do not retain the individual checking scalar forms, AG, AQ or H0G norms. Scalar variance summaries cannot recover B. Seeds plus the known synthetic operator permit an explicitly charged replay, but that would be new development computation, not recovery from scalar summaries. No numerical UCB transcript, empirical coverage rate or empirical certificate acceptance is fabricated here. The certificate's fallback behavior below follows from the deterministic inequality, not absent data.

The complete q23→32/s8 development anchor permits all six comparators at budget 96. The following means integrate fresh-final randomness offline; the historical heuristic averages its 32 saved checking repetitions per sketch. Exact risks never enter the observable certificate or heuristic. The certificate row is an analytic deduction; no new independent confidence-policy MSE was sampled.

![Six-method development anchor with analytic certificate](figures/six_method_development_anchor.png)

| method | mean_complete_policy_conditional_MSE | ratio_of_mean_MSE | fraction_paths_harmed_offline | acceptance | paid_selection_benefit_realized |
| --- | --- | --- | --- | --- | --- |
| plain24 | 0.320707 | 1 | 0 | not a checking policy | not a selector benefit metric |
| standard_m3 | 0.277056 | 0.86389 | 0.380859 | not a checking policy | not a selector benefit metric |
| paid_fallback | 0.66814 | 2.08333 | 1 | not a checking policy | not a selector benefit metric |
| ideal_paid_diagnostic | 0.369404 | 1.15184 | 0.514974 | not a checking policy | not a selector benefit metric |
| observable_certificate_analytic | 0.66814 | 2.08333 | 1 | 0 | 0 |
| historical_heuristic | 0.468079 | 1.45952 | 0.533529 | 0.560994 | 0.669692 |

The historical heuristic has 55,148 accepts among 98,304 saved main decisions, including 522 accepts harmful versus paid fallback and 8,957 harmful versus original unchecked risk. The certificate has zero acceptance and zero harmful acceptance analytically under the strict rule, while its fallback harms every positive-risk path because final probes shrink 50→24. This is not empirical confidence calibration. The prior actually sampled MSE ratios—standard 0.874689, heuristic 1.487064, fallback 2.114030 and ideal 1.170804—are preserved as inspected development evidence and are not a new test.

For the best new q28/s8 development alternative, certificate and fallback conditional mean MSE coincide at 0.501105273 (ratio 1.5625); ideal paid mean is 0.358093097. A q28 heuristic was not run after the failed gate, so its acceptance, harmful acceptance and MSE remain unavailable rather than inferred from q32 scalar summaries.

## Available benefit and matrix-level uncertainty

Net aggregate benefit realization is `(Roriginal-Rpolicy)/(Roriginal-Rideal_paid)`, defined only when its denominator is positive. Here that denominator is negative for all 16 calibrated alternatives, so this net-headroom metric is **undefined**, not a favorable ratio of two losses. Separately, paid-action selection benefit is `(Rfallback-Rpolicy)/(Rfallback-Rideal_paid)`. At the q32/s8 anchor the certificate realizes 0% of this paid selection benefit, while the old heuristic realizes 66.97%. That selection benefit still leaves heuristic risk above original risk. The paid selection fraction is not an information-cost repayment percentage.

| method | ratio_of_mean_MSE | matrix_ratio_p10 | matrix_ratio_median | matrix_ratio_p90 | bootstrap95_low | bootstrap95_high |
| --- | --- | --- | --- | --- | --- | --- |
| plain24 | 1 | 1 | 1 | 1 | 1 | 1 |
| standard_m3 | 0.86389 | 8.92862e-12 | 0.225671 | 2.09155 | 0.606779 | 1.02535 |
| paid_fallback | 2.08333 | 2.08333 | 2.08333 | 2.08333 | 2.08333 | 2.08333 |
| ideal_paid_diagnostic | 1.15184 | 1.19048e-11 | 0.300895 | 2.08333 | 0.809019 | 1.36713 |
| observable_certificate_analytic | 2.08333 | 2.08333 | 2.08333 | 2.08333 | 2.08333 | 2.08333 |
| historical_heuristic | 1.45952 | 1.19048e-11 | 0.525441 | 2.09698 | 1.06887 | 1.69587 |

Each matrix ratio first averages its 64 sketch paths and, for the old heuristic, 32 repeated checks. Matrix p10/median/p90 describe variation among matrices; the bootstrap interval describes the ratio of cohort means under 2,000 paired matrix-cluster resamples. The roster is inspected, designed development data, so these intervals are descriptive and supply no independent-test or online coverage claim. For the best q28/s8 alternative, the descriptive interval is [0.916989, 1.231326]; its individual-matrix median ratio is 0.710819. This variation is consistent with subset gains and uncertainty about another population. `tables/development_matrix_uncertainty.csv` retains all 16 alternatives and `development/matrix_alternative_summary.csv` retains every matrix. Wide intervals do not change the exact negative result for this finite cohort, and this finite result does not rule out another population or cohort.

## Query accounting, evidence and reproducibility

All old and new development action constructions use MatVecOracle and actual accepted ranks. A paid policy ledger is `qa+ra+s+L=96`; original is `23+r0+L0=96`, standard is `32+r32+Lstd=96`. The same-batch norm certificate reserves zero additional information queries. The development screen reserved checking/final costs in its offline risks but did not physically draw those probes; no reserved query is misrepresented as a performed measurement. The physical shared replay ledger is separate from each hypothetical standalone policy ledger. Any future complete-policy experiment must pay all checks/information and use fresh final probes.

| method | sketch_queries | basis_queries | checks | extra_norm_queries | fresh_final_queries | total_budget |
| --- | --- | --- | --- | --- | --- | --- |
| plain24 | 23 | 23 | 0 | 0 | 50 | 96 |
| standard_m3 | 32 | 32 | 0 | 0 | 32 | 96 |
| paid_fallback | 32 | 32 | 8 | 0 | 24 | 96 |
| ideal_paid_diagnostic | 32 | 32 | 8 | 0 | 24 | 96 |
| observable_certificate_analytic | 32 | 32 | 8 | 0 | 24 | 96 |
| historical_heuristic | 32 | 32 | 8 | 0 | 24 | 96 |

This table is the standalone budget for each q32/s8 anchor method if executed; it is not new physical work. The certificate still pays candidate construction and eight checks before returning its original basis. `tables/anchor_derived_path_risks.csv.gz` preserves the complete per-path comparison, with the certificate risk explicitly marked as analytically deduced rather than measured.

Raw files are in `development/`, including all 49,152 risk and policy-budget rows, 15,360 replayed action rows, original-action replication audits and physical query ledgers. `SCREEN_CONFIG.json`, `DEVELOPMENT_MATRIX_ROSTER.csv` and source hashes identify the development seeds and weights. `BOUND_AUDIT.md`, `TRANSCRIPT_AUDIT.md`, `development/VALIDATION.json`, `VALIDATION_DEVELOPMENT_INDEPENDENT.json` and certificate validation records supply checks. `PRESERVATION_AFTER.json` records unchanged prior study, proof-note and presentation files. Existing outputs and the presentation are not edited; only UROP_TRACKER.md gains this study's entry.

Use `REPRODUCE.md` to rebuild the screen into a new directory, rerun toy/certificate checks or regenerate this report from saved evidence. No independent production experiment was started because the aggregate headroom gate failed. The unresolved next question is a predeclared structural cohort and action/cost regime with aggregate headroom at a valid checking count, followed by useful observable acceptance on genuinely independent test matrices.
