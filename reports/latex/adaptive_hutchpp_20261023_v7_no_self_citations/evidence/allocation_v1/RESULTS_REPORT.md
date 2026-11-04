# Hutch++ MSE-optimal allocation: completed numerical results

Date: 2026-10-19. Status: **Completed specified run**. This report is generated only from checkpoints present at analysis time. The original starter and pilot are preserved.

**Sketch law:** the starter and every main-sweep policy use range sketches S with iid coordinate-Rademacher entries (independent ±1 signs). Fresh final residual probes are also coordinate-Rademacher and independent of S. The final-probe law fixes the conditional-risk formula; the separate range-sketch law determines the expectation over bases and therefore q*. The empirical results and rare-event counterexample concern the Rademacher range sketches used here.

The specifically requested manuscript filename was unavailable in accessible project files. The existing final-report version was consulted instead, preserving its distinction between attempted q, accepted rank r_q, and fresh final probes ell, as well as its exact coordinate-Rademacher risk and rare-capture caveats. The [implementation audit](../AUDIT.md) documents the fallback manuscript, starter-kit findings, mathematical checks, and independent numerical verification; [selected manuscript text](../manuscript_relevant_extract.txt) is retained for reproducibility.

## Main measured findings

- Across **433 fixed matrix configurations**, **35 spectral/graph groups**, and **1732 matrix-budget cases**, the **finite-Monte-Carlo estimates** of MSE-optimal attempted widths range from **0 to 118**; estimated q*/m ranges from **0 to 0.46875**. There are **44 sampled-zero cases without a structural population-zero guarantee**; their population optimum is unresolved by this Monte Carlo sweep.
- All completed cases use budgets [60, 96, 160, 256]; dimensions are [512, 2048, 8192]. Independent sketch paths per matrix range from 64 to 1024. Related matrices are grouped for train/test separation, and repeated sketch paths are never counted as additional matrix configurations.
- With increasing budget, the endpoint q*/m decreases for **42.49%** of fixed matrices, increases for **30.25%**, and is nonincreasing across all measured budgets for **63.97%**. This is descriptive of the completed grid; it is not a monotonicity theorem.

### Observed upper envelopes

| m | quantity | matrix_configurations | spectral_groups | min | median | p90 | p95 | p99 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 60 | q_opt_ratio | 433 | 35 | 0 | 0.0833333 | 0.366667 | 0.416667 | 0.45 | 0.466667 |
| 60 | q_near_5pct_ratio | 433 | 35 | 0 | 0 | 0.346667 | 0.4 | 0.433333 | 0.45 |
| 96 | q_opt_ratio | 433 | 35 | 0 | 0.125 | 0.375 | 0.40625 | 0.447917 | 0.447917 |
| 96 | q_near_5pct_ratio | 433 | 35 | 0 | 0.104167 | 0.364583 | 0.385417 | 0.427083 | 0.4375 |
| 160 | q_opt_ratio | 433 | 35 | 0 | 0.13125 | 0.36875 | 0.42125 | 0.4625 | 0.46875 |
| 160 | q_near_5pct_ratio | 433 | 35 | 0 | 0.09375 | 0.3425 | 0.40125 | 0.4625 | 0.4625 |
| 256 | q_opt_ratio | 433 | 35 | 0 | 0.128906 | 0.359375 | 0.396094 | 0.455781 | 0.460938 |
| 256 | q_near_5pct_ratio | 433 | 35 | 0 | 0.09375 | 0.3125 | 0.372656 | 0.445312 | 0.453125 |

The smallest tested cap meeting the criterion of at most 5% of configurations losing more than 5% MSE is:

| m | smallest_tested_cap_at_95pct |
| --- | --- |
| 60 | 0.4 |
| 96 | 0.4 |
| 160 | 0.45 |
| 256 | 0.4 |

A missing cap means none of the tested values up to 0.45 achieved the criterion. A cap uses the *best offline q inside the cap*; it does not specify a deployable allocation rule. These empirical envelopes and percentiles describe a deliberately chosen finite grid, with related spectral groups and unequal family representation. They are not population confidence limits or universal mathematical upper bounds. A 95% aggregate criterion can conceal complete failure on a smaller difficult family, so use the stratified CSV as well.

The exact smallest finite-sample cap, without restricting c to the candidate grid, is the `ceil(0.95*n)`-th smallest integer q_5% divided by m. This uses an integer order statistic rather than an interpolated percentile. Its achieved count can exceed 95% because of ties:

| scope | m | matrix_configurations | required_near_oracle_count | cap_q_integer | c_threshold | actual_coverage | smallest_tested_cap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full_grid | 60 | 433 | 412 | 24 | 0.4 | 0.963048 | 0.4 |
| full_grid | 96 | 433 | 412 | 37 | 0.385417 | 0.953811 | 0.4 |
| full_grid | 160 | 433 | 412 | 69 | 0.43125 | 0.953811 | 0.45 |
| full_grid | 256 | 433 | 412 | 96 | 0.375 | 0.95612 | 0.4 |
| positive_tail_psd | 60 | 288 | 274 | 24 | 0.4 | 0.972222 | 0.4 |
| positive_tail_psd | 96 | 288 | 274 | 40 | 0.416667 | 0.961806 | 0.45 |
| positive_tail_psd | 160 | 288 | 274 | 71 | 0.44375 | 0.951389 | 0.45 |
| positive_tail_psd | 256 | 288 | 274 | 101 | 0.394531 | 0.954861 | 0.4 |

These are finite-grid Monte Carlo thresholds, saved in `empirical_cap_thresholds.csv`; they inherit every unresolved rare-event and sampling limitation of q_5%.

**Rare-event counterexample for Rademacher range sketches:** for `A=u u^T`, `u=(e1+e2)/sqrt(2)`, each coordinate-Rademacher sketch column misses the range with probability 1/2. All q columns miss with probability `2^-q`; on failure r_q=0 and E_R=1/2, while on success the residual risk is zero. Therefore the exact population mean is `2^-q/(m-q)`, decreasing over all feasible fixed widths `0<=q<=m-2`. Its true optimum is `q*=m-2`, with ratios 0.9667, 0.9792, 0.9875, and 0.9922 for these four budgets. A small finite sample can appear identically zero after only several sketch columns. Thus a universal small cap is mathematically false for the Rademacher range sketches used here under rank-aware accounting, and Monte Carlo zero plateaus must not be promoted to population upper bounds. This analytic control is separate from the sampled synthetic grid. It does **not** give the same conclusion for Gaussian range sketches: for this rank-one matrix a Gaussian sketch column captures the range almost surely, so the smallest population-zero-risk width is q=1.

| m | true_q_opt | true_q5 | true_alpha_opt | true_minimum_mse | standard_expected_mse |
| --- | --- | --- | --- | --- | --- |
| 60 | 58 | 58 | 0.966667 | 1.73472e-18 | 2.38419e-08 |
| 96 | 94 | 94 | 0.979167 | 2.52435e-29 | 3.63798e-12 |
| 160 | 158 | 158 | 0.9875 | 1.36846e-48 | 1.03759e-18 |
| 256 | 254 | 254 | 0.992188 | 1.72723e-77 | 1.51166e-28 |

The exact analytic curves, enumeration checks, and independent large-path illustration are saved separately in `../exact_analytic_control.csv`, `../exact_analytic_control_summary.csv`, `../exact_analytic_control_verification.csv`, and `../ANALYTIC_RANK_ONE_CONTROL.md`. They are never pooled into the synthetic-grid percentiles.

### Sensitivity: rotated positive-tail PSDs and native graph Laplacians

This excludes coordinate controls, scalar/flat controls, signed controls, and exact-low-rank matrices. It retains nearly-flat positive spectra and native graph Laplacians. There are 288 fixed matrices and 29 groups. It reduces domination by trivial zero controls and avoids the demonstrated exact-rank rare-failure plateau, although finite Monte Carlo limitations remain for very small positive tails.

| m | quantity | min | median | p90 | p95 | p99 | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 60 | q_opt_ratio | 0 | 0.166667 | 0.383333 | 0.4 | 0.433333 | 0.45 |
| 60 | q_near_5pct_ratio | 0 | 0.15 | 0.355 | 0.4 | 0.433333 | 0.433333 |
| 96 | q_opt_ratio | 0 | 0.197917 | 0.395833 | 0.427083 | 0.447917 | 0.447917 |
| 96 | q_near_5pct_ratio | 0 | 0.166667 | 0.378125 | 0.416667 | 0.4375 | 0.4375 |
| 160 | q_opt_ratio | 0 | 0.20625 | 0.39375 | 0.45625 | 0.463313 | 0.46875 |
| 160 | q_near_5pct_ratio | 0 | 0.1625 | 0.36875 | 0.44375 | 0.4625 | 0.4625 |
| 256 | q_opt_ratio | 0 | 0.203125 | 0.375 | 0.417969 | 0.457031 | 0.460938 |
| 256 | q_near_5pct_ratio | 0 | 0.164062 | 0.356641 | 0.394531 | 0.449219 | 0.453125 |

Smallest tested empirical caps meeting the same 95% criterion on this subset:

| m | smallest_tested_cap_at_95pct |
| --- | --- |
| 60 | 0.4 |
| 96 | 0.45 |
| 160 | 0.45 |
| 256 | 0.4 |

Full subset tables are in `positive_tail_psd_upper_bounds.csv`, `positive_tail_psd_cap_summary.csv`, and `positive_tail_psd_policy_summary.csv`. These remain finite-grid Monte Carlo estimates.

### Do caps smaller than m/3 preserve near-oracle MSE?

| m | cap | fraction_near_oracle | fraction_losing_more_than_5pct | mean_excess_mse_over_fro2 | safe_ratio_cases |
| --- | --- | --- | --- | --- | --- |
| 60 | 0.1 | 0.568129 | 0.431871 | 0.00370446 | 332 |
| 60 | 0.2 | 0.743649 | 0.256351 | 0.00113822 | 332 |
| 60 | 0.25 | 0.808314 | 0.191686 | 0.000635233 | 332 |
| 60 | 0.333333 | 0.898383 | 0.101617 | 0.000172892 | 332 |
| 96 | 0.1 | 0.498845 | 0.501155 | 0.00212081 | 332 |
| 96 | 0.2 | 0.715935 | 0.284065 | 0.000796134 | 332 |
| 96 | 0.25 | 0.771363 | 0.228637 | 0.000459117 | 332 |
| 96 | 0.333333 | 0.86836 | 0.13164 | 7.23108e-05 | 332 |
| 160 | 0.1 | 0.533487 | 0.466513 | 0.0013472 | 332 |
| 160 | 0.2 | 0.706697 | 0.293303 | 0.000575037 | 332 |
| 160 | 0.25 | 0.752887 | 0.247113 | 0.000405185 | 332 |
| 160 | 0.333333 | 0.886836 | 0.113164 | 0.000194899 | 332 |
| 256 | 0.1 | 0.52194 | 0.47806 | 0.000729804 | 332 |
| 256 | 0.2 | 0.718245 | 0.281755 | 0.000276553 | 332 |
| 256 | 0.25 | 0.794457 | 0.205543 | 0.000153536 | 332 |
| 256 | 0.333333 | 0.909931 | 0.0900693 | 6.60212e-05 | 332 |

These completed measurements answer this question only for the tested configurations. Substantially smaller caps are useful only where their measured loss fractions and family-specific excess risks are acceptable.

### When does 3% work?

Two useful criteria differ: 3% can be within 5% of the estimated per-matrix unrestricted oracle, or it can reduce MSE relative to standard Hutch++. A rule can beat standard substantially while still missing the best achievable MSE by more than 5%. The positive fixed 3% rule does not equal q=0, so it can add variance to coordinate-diagonal matrices whose q=0 risk is exactly zero. The compact table shows the two frequencies and savings in mean Frobenius-normalized MSE; detailed safe ratios, denominator scales, statuses, and absolute differences remain in `three_percent_family_diagnostics.csv`.

| family | stratum | n | within_5pct_oracle_fraction | beats_standard_fraction | normalized_MSE_saving_pct |
| --- | --- | --- | --- | --- | --- |
| exact_low_rank | coordinate/scalar | 12 | 0 | 0 | NA |
| exact_low_rank | exact rank; MC unresolved | 44 | 0.25 | 0 | NA |
| exp | coordinate/scalar | 48 | 0 | 0.4375 | 54.3051 |
| exp | rotated/native PSD | 176 | 0.25 | 0.25 | -26.9857 |
| flat | coordinate/scalar | 12 | 0 | 1 | 96.3288 |
| graph_block | rotated/native PSD | 24 | 0 | 1 | 70.8109 |
| graph_er | rotated/native PSD | 24 | 0 | 1 | 70.9401 |
| graph_hub | rotated/native PSD | 24 | 0 | 0.0833333 | -255.661 |
| graph_path | rotated/native PSD | 12 | 0 | 1 | 64.4195 |
| graph_star | rotated/native PSD | 12 | 0 | 1 | 96.1131 |
| nearly_flat | coordinate/scalar | 12 | 0 | 1 | 96.3286 |
| nearly_flat | rotated/native PSD | 44 | 0 | 1 | 96.261 |
| nearly_low_rank | coordinate/scalar | 24 | 0 | 0 | -3.58475e+06 |
| nearly_low_rank | rotated/native PSD | 88 | 0 | 0 | -9.29486e+06 |
| power | coordinate/scalar | 60 | 0 | 0.5 | 42.6247 |
| power | rotated/native PSD | 220 | 0.05 | 0.236364 | -21.8811 |
| signed_power | coordinate/scalar | 24 | 0 | 0.625 | 30.1688 |
| signed_power | signed | 88 | 0.0340909 | 0.568182 | 18.0351 |
| signed_step | coordinate/scalar | 24 | 0 | 0.125 | -114.768 |
| signed_step | signed | 88 | 0 | 0.0340909 | -449.308 |
| smooth_knee | coordinate/scalar | 24 | 0 | 0.416667 | 60.447 |
| smooth_knee | rotated/native PSD | 88 | 0.25 | 0.25 | -44.7624 |
| step | coordinate/scalar | 96 | 0 | 0.510417 | 59.7149 |
| step | rotated/native PSD | 352 | 0.247159 | 0.309659 | -20.4261 |
| two_step | coordinate/scalar | 24 | 0 | 0.25 | 37.1787 |
| two_step | rotated/native PSD | 88 | 0.125 | 0.125 | -87.291 |

Selected non-coordinate examples with the lowest safely defined 3%-to-standard ratio within each represented family (illustrative favorable cases, not an additional validation sample):

| family | orientation | d | m | q | mean_mse | standard_mse | mse_ratio_to_standard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| graph_star | native | 8192 | 256 | 8 | 0.0667313 | 1.95623 | 0.0341122 |
| nearly_flat | double_walsh | 2048 | 96 | 3 | 0.0688354 | 1.97491 | 0.034855 |
| step | haar | 512 | 256 | 8 | 2.13384e-05 | 0.000164892 | 0.129408 |
| graph_er | native | 512 | 256 | 8 | 40.4386 | 192.218 | 0.210379 |
| graph_block | native | 512 | 256 | 8 | 40.5045 | 191.745 | 0.211241 |
| graph_path | native | 512 | 96 | 3 | 22.7798 | 64.8235 | 0.351413 |
| power | double_walsh | 512 | 256 | 8 | 1.86456e-05 | 4.47967e-05 | 0.416228 |
| signed_power | double_walsh | 8192 | 256 | 8 | 0.002193 | 0.00496285 | 0.441883 |

### A small-q risk reversal hidden by aggregate stability

The individual 3% policy can remain severely under-resolved even when selected q values and aggregate cap statistics are stable. For matrix **af53d49d614d0926** (nearly-low-rank PSD, d=512, nominal k=8, tail=1e-05, double_walsh, m=256), 3% rounds to q=8. Its mean conditional MSE rises from **2.30001e-11 on 64 paths** to **4.59231e-06 on 1024 paths**, an observed **199665-fold increase**. Its ratio to standard changes from **0.139684** to **27889.9**. Thus an initially favorable comparison reverses after additional sketches.

| orientation | initial_mse | final_mse | mse_increase_factor | initial_mse_ratio_to_standard | final_mse_ratio_to_standard |
| --- | --- | --- | --- | --- | --- |
| double_walsh | 2.30001e-11 | 4.59231e-06 | 199665 | 0.139684 | 27889.9 |
| walsh | 8.24786e-09 | 6.8523e-06 | 830.798 | 50.0759 | 41603 |
| haar | 3.76011e-10 | 2.60241e-07 | 692.111 | 2.28368 | 1580.56 |
| double_walsh | 6.30583e-09 | 3.65111e-06 | 579.005 | 38.2986 | 22175 |
| haar | 9.47801e-07 | 5.23102e-06 | 5.51912 | 5756.12 | 31768.7 |

Across these 5 d=512, tail=1e-5, q=8 controls, accepted numerical rank is **8 on every path**. Full accepted rank does not guarantee adequate capture of the dominant spectral block. The largest single path contributes **61.6–97.2%** of its measured MSE sum; the top five contribute at least **99.68%**. Relative sketch Monte Carlo standard errors remain **67.5–97.2%** after 1,024 paths. These exact conditional risks expose rare poor range capture, and their expected-MSE magnitudes remain noisy. Stable optima or global envelopes do not establish precision for each small-q policy. The archived-versus-final comparison and path-contribution diagnostics are preserved in `../rare_event_3pct_convergence_audit.csv`; this is a measured convergence finding, separate from the numerical-warning review.


### Separate independent small-prefix follow-up

A focused follow-up for the same difficult matrix completed **16384 fresh independent sketch paths** in **40.808 seconds**, starting at canonical trial index 1024. It evaluates only prefixes q=0 through 16; the comparison widths [8, 10, 11] were frozen before these new paths. Canonical sketch draws match the main experiment's full draw shape. This diagnostic is **separate from the 36160 main full-curve paths** and is never pooled into the unrestricted-oracle, cap, or common-ratio tables.

At m=256, the completed independent-path measurements are:

| q | fresh_paths | mean_conditional_mse | mse_se | relative_mc_se | largest_path_fraction | top5_path_fraction |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 16384 | 4.15007e-06 | 1.10504e-06 | 0.26627 | 0.116943 | 0.496808 |
| 10 | 16384 | 8.3363e-12 | 2.28704e-14 | 0.00274347 | 0.00190959 | 0.00557882 |
| 11 | 16384 | 9.1703e-12 | 2.93365e-16 | 3.19908e-05 | 7.88286e-05 | 0.000370454 |

Paired differences for the frozen widths are:

| frozen_q1 | frozen_q2 | mean_difference | paired_difference_se | normal_ci_lower | normal_ci_upper |
| --- | --- | --- | --- | --- | --- |
| 8 | 10 | 4.15006e-06 | 1.10504e-06 | 1.98419e-06 | 6.31594e-06 |
| 8 | 11 | 4.15006e-06 | 1.10504e-06 | 1.98419e-06 | 6.31594e-06 |

The completed paths show q=8 has much larger MSE than q=10 or q=11 on this matrix. The paired normal intervals are diagnostic approximations, not certificates or simultaneous bounds. Even after the extension, q=8's relative Monte Carlo SE is **26.6%**, so its expected-MSE magnitude is still not precisely converged. `../focused_prefix_followup/convergence_milestones.csv` records how the estimates and dominant-path contributions change with sample count. These observations support the poor-capture explanation while leaving unobserved rarer events and the unrestricted population-optimal q unresolved.

Observed q=8 milestones within these new paths:

| fresh_paths | mean_mse | mse_se | largest_path_fraction | top5_path_fraction |
| --- | --- | --- | --- | --- |
| 100 | 5.8832e-09 | 5.75459e-09 | 0.978232 | 0.9987 |
| 256 | 3.52416e-09 | 2.5456e-09 | 0.637911 | 0.995499 |
| 1024 | 5.41953e-08 | 4.7623e-08 | 0.874936 | 0.987555 |
| 2048 | 3.64545e-06 | 3.14901e-06 | 0.85254 | 0.999387 |
| 4096 | 4.28814e-06 | 2.54143e-06 | 0.45271 | 0.994368 |
| 8192 | 4.26842e-06 | 1.59186e-06 | 0.227401 | 0.746669 |
| 16384 | 4.15007e-06 | 1.10504e-06 | 0.116943 | 0.496808 |

Direct dense PAP checks of 3 high-risk main-path sketches at q=8 and their q=10 prefixes reproduce the conditional energies, with maximum energy discrepancy / ||A||F² **1.922e-15**. They confirm inadequate dominant-subspace capture despite full accepted rank; see `../focused_prefix_followup/dense_residual_checks.csv`.


### Practical policies and held-out tuning

The common ratio is selected on training spectral/graph groups by minimizing mean MSE/||A||F², pooled across the four budgets. All orientations, dimensions, and seeds belonging to a group share its split. The ratio grid is 0, 0.01, ..., 0.45 plus 1/3. Fixed percentages round q=floor(cm+0.5), while standard Hutch++ uses floor(m/3). Every policy uses the same total production budget m=q+r+ell, with rank-aware ell. Tuning is offline; production query counts exclude offline exact-risk evaluation.

| ratio | training_mean_mse_over_fro2 | train_matrix_budget_cases | test_matrix_budget_cases | train_groups | test_groups |
| --- | --- | --- | --- | --- | --- |
| 0.24 | 0.00442566 | 988 | 744 | 19 | 16 |

| method | matrix_budget_cases | mean_actual_mse | mean_mse_over_fro2 | ratio_of_mean_normalized_mses | saving_vs_standard_pct | fraction_worse_than_standard_5pct |
| --- | --- | --- | --- | --- | --- | --- |
| fixed_03pct | 1732 | 430.866 | 0.00839427 | 1.35226 | -35.226 | 0.661663 |
| fixed_05pct | 1732 | 282.706 | 0.00742947 | 1.19684 | -19.6838 | 0.599307 |
| fixed_10pct | 1732 | 140.164 | 0.00594035 | 0.956951 | 4.30491 | 0.46709 |
| fixed_15pct | 1732 | 95.8861 | 0.00526908 | 0.848814 | 15.1186 | 0.367783 |
| fixed_20pct | 1732 | 82.3934 | 0.00511301 | 0.823672 | 17.6328 | 0.303118 |
| fixed_25pct | 1732 | 80.0929 | 0.00522574 | 0.841832 | 15.8168 | 0.255774 |
| offline_tuned_group_holdout | 744 | 150.959 | 0.00613645 | 0.802073 | 19.7927 | 0.245968 |
| oracle_fixed_matrix | 1732 | 28.3155 | 0.00338328 | 0.545023 | 45.4977 | 0 |
| oracle_smallest_near5 | 1732 | 28.3435 | 0.00343499 | 0.553353 | 44.6647 | 0 |
| standard_m_over_3 | 1732 | 98.425 | 0.00620758 | 1 | 0 | 0 |

Fixed and oracle rows in this table summarize the whole completed grid; the learned group-holdout row summarizes held-out cases only. For a matched held-out comparison use `policy_heldout_summary.csv`. The plotted comparison uses this matched subset. Actual unnormalized MSE is supplied per configuration; pooling it across arbitrary matrix scales is less interpretable than the declared Frobenius normalization. The saving reported for a tuned ratio is the reduction in the ratio of *mean normalized risks*, not the mean of unstable per-case ratios.

| method | matrix_budget_cases | mean_mse_over_fro2 | saving_vs_standard_pct |
| --- | --- | --- | --- |
| fixed_03pct | 744 | 0.00774464 | -1.22742 |
| fixed_05pct | 744 | 0.00712164 | 6.91558 |
| fixed_10pct | 744 | 0.00626065 | 18.1694 |
| fixed_15pct | 744 | 0.00596219 | 22.0704 |
| fixed_20pct | 744 | 0.00597792 | 21.8648 |
| fixed_25pct | 744 | 0.00625487 | 18.2448 |
| offline_tuned_group_holdout | 744 | 0.00613645 | 19.7927 |
| oracle_fixed_matrix | 744 | 0.00394476 | 48.4395 |
| oracle_smallest_near5 | 744 | 0.00400482 | 47.6545 |
| standard_m_over_3 | 744 | 0.00765074 | 0 |

On this matched held-out sample, the predefined **15%** allocation has lower mean normalized MSE than the training-selected **24%** rule: **0.00596219 versus 0.00613645**. Their measured savings against standard are **22.070% and 19.793%**, respectively. The learned rule remains the ratio selected using training groups; this observed held-out ranking is reported without retuning on the held-out results. It demonstrates limited transfer of the best common training ratio on this particular matrix-group split.

Measured leave-one-family-label-out results:

| family | trained_ratio | matrix_budget_cases | mean_mse_over_fro2 | saving_vs_standard_pct | fraction_worse_than_standard_5pct |
| --- | --- | --- | --- | --- | --- |
| exact_low_rank | 0.2 | 56 | 1.276e-06 | NA | 0.0178571 |
| exp | 0.2 | 224 | 0.00833745 | 15.3668 | 0.651786 |
| flat | 0.2 | 12 | 0.00054058 | 65.5288 | 0 |
| graph_block | 0.2 | 24 | 0.0036914 | 48.2732 | 0 |
| graph_er | 0.2 | 24 | 0.00367985 | 48.3164 | 0 |
| graph_hub | 0.2 | 24 | 0.000107666 | 17.2521 | 0.208333 |
| graph_path | 0.2 | 12 | 0.0103859 | 44.3921 | 0 |
| graph_star | 0.2 | 12 | 8.49322e-07 | 65.3156 | 0 |
| nearly_flat | 0.2 | 56 | 0.000639086 | 65.4284 | 0 |
| nearly_low_rank | 0.2 | 112 | 3.35952e-06 | -2781.63 | 0.0625 |
| power | 0.22 | 280 | 0.00233075 | 28.1637 | 0 |
| signed_power | 0.22 | 112 | 0.00555575 | 31.771 | 0 |
| signed_step | 0.19 | 112 | 0.00354554 | -72.8335 | 0.401786 |
| smooth_knee | 0.19 | 112 | 0.00942954 | 3.22056 | 0.696429 |
| step | 0.22 | 448 | 0.00726414 | 17.4737 | 0.323661 |
| two_step | 0.19 | 112 | 0.00671902 | 2.04017 | 0.785714 |

The learned common ratio reduces mean normalized MSE in **13 of 15** family-label holdouts with safely positive standard risk. Performance varies substantially: the worst label is **nearly_low_rank**, with **28.82 times** standard mean normalized MSE. Zero or near-zero standard-risk rows retain absolute comparisons and show NA for relative savings. These results provide no uniform cross-family improvement guarantee.

The detailed leave-one-family-label-out training/evaluation records are in `common_ratio_tuning.csv` and `allocation_policy_comparison.csv`. This is exploratory validation on generator labels. Step, nearly-low-rank, and exact-low-rank labels share spectral construction, so this does not establish generalization to independent unseen spectral classes. The averages above can also hide the individual rare-event instability documented for the small-q near-low-rank controls.

## Matrix structure and difficult cases

### Same matrix, different budgets

Selected matrices expose both approximately stable absolute sketch widths and changes in whether a larger dominant subspace is affordable. Examples are selected by declared spectral parameters, not by a fitted predictive rule:

| example | id | family | param | tail_floor | orientation | d |
| --- | --- | --- | --- | --- | --- | --- |
| A | 2931ac8319d95cc1 | step | 96 | 0.01 | double_walsh | 512 |
| B | 327d4aef21f39006 | step | 8 | 0.01 | double_walsh | 512 |
| C | 09b68dc0d89ba1cd | exp | 0.015 | 0.005 | double_walsh | 512 |
| D | 152bb7091376357a | power | 1.8 | 0.005 | double_walsh | 512 |

| example | m | q_opt | q_near_5pct | q_opt_ratio | mean_mse_opt | mean_mse_std |
| --- | --- | --- | --- | --- | --- | --- |
| A | 60 | 0 | 0 | 0 | 2.53606 | 6.3197 |
| A | 96 | 0 | 0 | 0 | 1.58504 | 3.41983 |
| A | 160 | 0 | 0 | 0 | 0.951021 | 1.42688 |
| A | 256 | 111 | 110 | 0.433594 | 0.000915185 | 0.245365 |
| B | 60 | 16 | 16 | 0.266667 | 0.000170281 | 0.000221734 |
| B | 96 | 18 | 16 | 0.1875 | 7.20567e-05 | 0.000191426 |
| B | 160 | 18 | 17 | 0.1125 | 3.48662e-05 | 0.000176716 |
| B | 256 | 18 | 17 | 0.0703125 | 1.96518e-05 | 0.00016505 |
| C | 60 | 0 | 0 | 0 | 0.823144 | 1.78148 |
| C | 96 | 0 | 0 | 0 | 0.514465 | 0.897766 |
| C | 160 | 24 | 0 | 0.15 | 0.296293 | 0.353868 |
| C | 256 | 86 | 69 | 0.335938 | 0.110144 | 0.110215 |
| D | 60 | 16 | 14 | 0.266667 | 0.000242581 | 0.000274434 |
| D | 96 | 22 | 18 | 0.229167 | 9.76138e-05 | 0.000129271 |
| D | 160 | 27 | 22 | 0.16875 | 4.18762e-05 | 7.30294e-05 |
| D | 256 | 31 | 25 | 0.121094 | 2.15417e-05 | 5.39669e-05 |

Example A (step, parameter 96, tail 0.01, d=512, double_walsh) has estimated q* values **0, 0, 0, 111** at budgets **60, 96, 160, 256**; q*/m changes from **0 to 0.4336**.

For example A, the smallest budget allows at most 29 full-rank sketch columns, fewer than its 96 dominant directions, whereas the largest budget can afford that subspace. The observed switch toward q=111 is consistent with this entry cost for capturing the dominant spectral block. The direction-counting obstruction is structural; attributing the observed numerical transition to it is an interpretation of this example, not a general fitted law.

Example B (step, parameter 8, tail 0.01, d=512, double_walsh) has estimated q* values **16, 18, 18, 18** at budgets **60, 96, 160, 256**; q*/m changes from **0.2667 to 0.07031**.

For example B, a roughly stable absolute sketch width (16 to 18) accompanies a larger final-probe budget, so its fraction falls without requiring a fixed proportional allocation.

Example C (exp, parameter 0.015, tail 0.005, d=512, double_walsh) has estimated q* values **0, 0, 24, 86** at budgets **60, 96, 160, 256**; q*/m changes from **0 to 0.3359**.

Example D (power, parameter 1.8, tail 0.005, d=512, double_walsh) has estimated q* values **16, 22, 27, 31** at budgets **60, 96, 160, 256**; q*/m changes from **0.2667 to 0.1211**.

The risk denominator explains why residual suppression alone is insufficient: every attempted and accepted sketch column leaves fewer fresh residual probes. A larger q wins only when its change in off-diagonal residual energy compensates for this cost. The matrix examples do not support forcing a single proportional law across all spectral regimes.

For the rotated positive-tail PSD/native graph subset, endpoint q*/m decreases in **47.92%** of fixed matrices, increases in **42.36%**, and is nonincreasing across every measured budget in **49.65%**. This removes the many coordinate and scalar controls with identically zero optimal fractions. Family-level endpoint changes are:

| family | matrix_configurations | median_endpoint_change | fraction_decreasing | fraction_increasing | fraction_nonincreasing_all_budgets |
| --- | --- | --- | --- | --- | --- |
| exact_low_rank | 14 | -0.102083 | 0.785714 | 0 | 1 |
| exp | 56 | 0 | 0.357143 | 0.428571 | 0.410714 |
| flat | 3 | 0 | 0 | 0 | 1 |
| graph_block | 6 | 0 | 0 | 0 | 1 |
| graph_er | 6 | 0 | 0 | 0 | 1 |
| graph_hub | 6 | 0.117188 | 0 | 0.666667 | 0.333333 |
| graph_path | 3 | 0 | 0 | 0 | 1 |
| graph_star | 3 | -0.0127604 | 1 | 0 | 1 |
| nearly_flat | 14 | 0 | 0 | 0 | 1 |
| nearly_low_rank | 28 | -0.127604 | 0.785714 | 0 | 1 |
| power | 70 | -0.00520833 | 0.514286 | 0.271429 | 0.657143 |
| signed_power | 28 | 0 | 0.464286 | 0.321429 | 0.607143 |
| signed_step | 28 | -0.139453 | 0.785714 | 0 | 1 |
| smooth_knee | 28 | 0 | 0.392857 | 0.392857 | 0.571429 |
| step | 112 | 0 | 0.339286 | 0.446429 | 0.553571 |
| two_step | 28 | 0.0135417 | 0.285714 | 0.5 | 0.214286 |

### Orientation changes the objective at fixed eigenvalues

| family | param | tail_floor | orientation | d | m | mean_mse_q0 | q_opt | mean_mse_opt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step | 8 | 0.01 | coordinate | 512 | 160 | 0 | 0 | 0 |
| step | 8 | 0.01 | double_walsh | 512 | 160 | 0.0961361 | 18 | 3.48662e-05 |
| step | 8 | 0.01 | haar | 512 | 160 | 0.0961124 | 19 | 3.77593e-05 |
| step | 8 | 0.01 | walsh | 512 | 160 | 0.0964786 | 18 | 3.55485e-05 |

For the matched coordinate-aligned spectrum, q=0 leaves a diagonal matrix, so coordinate-Rademacher probes have exactly zero variance. Rotating the same eigenvalues can create positive off-diagonal energy and make a nonzero sketch useful. This direct comparison shows why eigenvalues, stable rank, or dominant rank alone cannot specify the Rademacher MSE-optimal allocation. Source rows and matrix IDs are retained in `matched_orientation_examples.csv`; budget trajectories are in `budget_trajectory_examples.csv`.

Largest observed optimal fractions:

| family | param | tail_floor | orientation | d | m | q_opt | q_opt_ratio | q_near_5pct | q_boot_p025 | q_boot_p975 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| step | 64 | 0.01 | double_walsh | 2048 | 160 | 75 | 0.46875 | 74 | 74 | 76 |
| step | 64 | 0.01 | double_walsh | 2048 | 160 | 75 | 0.46875 | 74 | 75 | 75 |
| step | 64 | 0.01 | walsh | 2048 | 160 | 75 | 0.46875 | 74 | 75 | 76 |
| signed_step | 32 | 0.005 | double_walsh | 512 | 60 | 28 | 0.466667 | 27 | 27 | 28 |
| step | 64 | 0.01 | double_walsh | 512 | 160 | 74 | 0.4625 | 74 | 74 | 74 |
| smooth_knee | 50 | 0.005 | double_walsh | 512 | 160 | 74 | 0.4625 | 73 | 73 | 74 |
| step | 64 | 0.01 | double_walsh | 512 | 160 | 74 | 0.4625 | 73 | 73 | 75 |
| smooth_knee | 50 | 0.005 | walsh | 512 | 160 | 74 | 0.4625 | 72 | 73 | 74 |
| step | 64 | 0.01 | walsh | 512 | 160 | 74 | 0.4625 | 73 | 73 | 74 |
| step | 64 | 0.01 | haar | 512 | 160 | 74 | 0.4625 | 74 | 74 | 75 |
| step | 64 | 0.01 | haar | 512 | 160 | 74 | 0.4625 | 74 | 74 | 75 |
| smooth_knee | 50 | 0.005 | haar | 512 | 160 | 74 | 0.4625 | 73 | 73 | 74 |

The structure table reports descriptive Spearman associations. Repeated budgets and related groups are dependent, and orientation is categorical, so these coefficients are not evidence of causal explanation or independent population tests. The heterogeneous generator parameter is never pooled across families: ranks and decay constants have different meanings. The leading absolute correlations with q*/m are:

| feature | spearman_descriptive | matrix_budget_cases |
| --- | --- | --- |
| tail_floor | 0.189989 | 1732 |
| tail_energy | 0.158022 | 952 |
| stable_rank | -0.127992 | 1636 |
| effective_rank | -0.0943706 | 1636 |
| d | -0.0730949 | 1732 |
| m | 0.0726551 | 1732 |
| dominant_rank | -0.00384822 | 952 |

Orientation-stratified descriptive summaries (family composition differs across orientations):

| orientation | matrix_budget_cases | median_alpha_opt | max_alpha_opt | median_alpha_near5 |
| --- | --- | --- | --- | --- |
| coordinate | 360 | 0 | 0 | 0 |
| double_walsh | 696 | 0.1875 | 0.46875 | 0.15625 |
| haar | 232 | 0.183333 | 0.4625 | 0.166667 |
| native | 96 | 0 | 0.21875 | 0 |
| walsh | 348 | 0.1875 | 0.46875 | 0.15625 |

Largest within-family-and-orientation spectral associations, restricted to strata with at least three distinct spectral groups:

| family | orientation | feature | spearman_descriptive | matrix_configurations | spectral_groups |
| --- | --- | --- | --- | --- | --- |
| exp | haar | spectral_decay_parameter | 0.430778 | 8 | 4 |
| exp | haar | stable_rank | -0.430778 | 8 | 4 |
| exp | haar | effective_rank | -0.430778 | 8 | 4 |
| exp | double_walsh | stable_rank | -0.414574 | 24 | 4 |
| exp | walsh | stable_rank | -0.410872 | 12 | 4 |
| exp | double_walsh | spectral_decay_parameter | 0.395763 | 24 | 4 |
| exp | walsh | spectral_decay_parameter | 0.389203 | 12 | 4 |
| power | walsh | stable_rank | -0.342003 | 15 | 5 |
| power | walsh | spectral_decay_parameter | 0.334661 | 15 | 5 |
| exp | walsh | effective_rank | -0.325601 | 12 | 4 |
| power | double_walsh | stable_rank | -0.323231 | 30 | 5 |
| power | double_walsh | spectral_decay_parameter | 0.313786 | 30 | 5 |
| exp | double_walsh | effective_rank | -0.312403 | 24 | 4 |
| power | double_walsh | effective_rank | -0.254868 | 30 | 5 |
| power | walsh | effective_rank | -0.244606 | 15 | 5 |

Stable rank, effective rank, spectral tail energy, and dominant rank are evaluator-known descriptors. They are generally not free in a matrix-free application. Dimension and budget are known; exact spectrum and orientation labels are generator metadata. No online controller, confidence certificate, or new estimator was built. No predictive allocation formula is claimed from these descriptive correlations.

The descriptor definitions are `stable_rank = sum(lambda_i^2)/max_i |lambda_i|^2` and `effective_rank = (sum_i |lambda_i|)^2/sum_i lambda_i^2`. The latter is a **participation rank**, not an entropy rank. `dominant_rank` is the generator's nominal head or knee width k for the applicable spectral families, rather than the algebraic rank of A. Relative tail energy is `sum_(i>k) lambda_i^2 / sum_i lambda_i^2` after that nominated block. Missing descriptors remain missing for operators without the corresponding supplied spectral metadata.

## Mathematical target and numerical conventions

For a fixed matrix and attempted width q, each independent sketch path produces an accepted numerical rank r_q and a basis Q_q. The exact conditional risk is

`MSE(q | Q_q) = 2 [||P_q A P_q||F² - ||diag(P_q A P_q)||²] / (m-q-r_q)`.

The target is the minimizer of the **mean conditional MSE over iid coordinate-Rademacher range-sketch paths S**, computed after applying the rank-aware denominator separately on each path. All allocation policies use this same S law. Independent fresh coordinate-Rademacher final probes are integrated out; no final-probe Monte Carlo noise is included. Changing the range-sketch law changes the distribution of Q_q and can change the optimum even while the final-probe conditional-risk formula remains the same. q=0 is always supported. Candidate fixed widths obey q+min(q, known rank bound)<m, making them valid for every possible sketch path; every such integer prefix is included, with actual r_q in the denominator. The runner must supply enough prefixes to cover this full domain, including exact low rank. `feasible_q_complete` records the coverage check; incomplete coverage prevents interpreting an observed minimum as unrestricted.

The primary optimum chooses the smallest width in a relative floating-point tie (64 machine epsilons times the minimum); q_5% chooses the smallest mean risk <=1.05 times the minimum with the same relative epsilon allowance. **No absolute MSE floor is used to select q or q_5%.** A zero sampled-mean minimum therefore permits only zero sampled-mean risks in either set. A positive near-zero minimum stays positive. `min_mse_scale_near_zero` is a diagnostic only. Relative comparison ratios are suppressed when a denominator is zero or <=1024 machine epsilons times the natural scale 2||A||F²/m; absolute and Frobenius-scaled differences and >5% loss flags remain available. This does not redefine which widths are optimal.

The primary cross-matrix normalization is MSE/||A||F². Optional trace-normalized MSE is undefined when `trace(A)^2 <= 1024*eps*||A||F²`, including zero-trace signed controls; those entries are NA with `trace_normalization_status`. This guard affects reporting only and does not alter the MSE objective or allocation selection.

A zero observed mean over finitely many sketches need not equal zero population expected MSE. In a rotated exact-low-rank case, all sampled sketches can span the range while rare rank-deficient Rademacher sketches still have positive probability. `sample_mean_mse_zero` records the observation; `population_zero_structural` certifies only coordinate-diagonal or scalar q=0 controls (or the zero matrix). Widths selected from sampled-zero plateaus and their cap-loss fractions require this distinction. Nonparametric resampling cannot discover unobserved rare rank failures and can yield a degenerate optimum interval.

Paired resampling draws complete sketch paths with replacement, retaining dependence across q and budgets. It uses 200 deterministic bootstrap replicates for matrices with at least 32 paths, and reports the bootstrap selected-q frequency and 2.5/97.5 percentiles. The median frequency of reselecting the empirical optimum is 0.84 across eligible matrix-budget cases. These are Monte Carlo stability diagnostics. Pointwise standard errors describe sketch randomness. Paired policy-difference intervals hold the selected q fixed; they do not remove selection bias. The empirical oracle is selected and measured on the same finite sketch sample and can be optimistic. A pathwise oracle selects q separately on each random path and is saved only in `pathwise_oracle_diagnostics.csv`; it is not the primary target.

## Completed execution and reproducibility

- Main manifest reports status **complete**, base-sweep job wall time **3004.895037292037 seconds**, workers **4**. Refinement wall time is separately **576.8272269999143 seconds**. Checkpoint counts independently determine which data enter this report.
- Sum of per-path elapsed times across workers: 13036.483 seconds. These wall-clock path durations include process scheduling/waiting effects; their sum is neither job wall time nor CPU time. Analysis elapsed time: 58.371 seconds.
- Exact matrix definitions, configuration IDs, and splits: `manifest.json`. Exact sketch seeds and risk ingredients: `checkpoints/*.npz`. All requested per-q mean curves: `risk_curves_by_q.csv`.
- Automated suite `../validation.xml`: **{'tests': 54, 'failures': 0, 'errors': 0, 'skipped': 0}**. Analysis tests include zero-scale selection, rank-aware averaging, fixed-q domain coverage, padding rejection, and preservation of paired bootstrap differences. Separate analytic-control validation status: **passed**; this includes exhaustive sign-pair enumerations and numerical sketch checks, documented in `../exact_analytic_control_tests.json`.
- Representative benchmark record `../BENCHMARK.json`: **{'benchmark_complete': 'complete', 'configurations': 6, 'paths': 192, 'wall_seconds': 19.101768125081435, 'workers': 3, 'maximum_worker_peak_rss_bytes': 395591680, 'main_target_configurations': 433, 'main_paths_per_configuration': 64, 'main_target_paths': 27712, 'main_workers': 4, 'projection_note': 'Benchmark class timings suggest roughly 20-35 minutes on this occupied local machine; this is an estimate, not completion.'}**. The benchmark includes d=8192 spectral and sparse graph cases. Measured per-worker peak memory is reported there; it is not total-machine memory. `../matched_speed_comparison.json` compares the original and revised implementations on matched individual paths; it is a small timing check on an occupied machine, not a universal speedup claim.
- Runtime and numerical diagnostics: `runtime_numerical_diagnostics.csv`. Full numerical fallback details remain in checkpoint diagnostic JSON.
- 0 planned configurations lack checkpoints at report time. No result from an absent or unfinished checkpoint is included.
- Figures are Python-generated PNG/SVG/PDF with editable vector text and source CSVs in `figures/`. Curve shading is mean +/-1.96 sketch standard errors, without simultaneous-coverage claims. Scatter points are fixed matrix-budget cases. Figure source data preserve zeros.


### Recorded numerical-warning review

| field | recorded_value |
| --- | --- |
| status | resolved |
| cause_statement | Unused C-order padding produced a BLAS/vectorized overflow flag; poisoned unused lanes reproduce it while active columns remain finite and bounded. Zero-initialization removes the trigger. |
| configurations_replayed | 3 |
| paths_replayed | 768 |
| energies_match | True |
| ranks_match | True |
| strict_arithmetic_passed | True |
| artifact_markdown_path | NUMERICAL_WARNING_REVIEW.md |

The review above is read from `numerical_warning_review.json`; the full record is preserved in `analysis_summary.json`. Its cause statement and replay outcomes are reported as recorded, without inferring a cause from finite output arrays or orthogonality checks alone.


### Completed convergence and stability checks

Completed post-hoc refinement covers **24 matrices / 96 matrix-budget cases**, increasing paths from 64 to **256–1024**. The empirical optimum is unchanged in **68.75%** of these cases; maximum |Δq*| is **1**. The smallest near-5% width is unchanged in **81.25%**, with maximum |Δq5| **1**. The subset was selected after observing upper-envelope, low-rank, dimension, and instability diagnostics; it is a convergence check, not independent held-out policy evaluation. Original 64-path selected checkpoints and all original summary CSVs are preserved under `stage3_64paths/`. Refinement status: **complete**. See `convergence_comparison.csv` and `refinement.json`. These checks cannot establish absence of unobserved rare Rademacher rank failures.

The full-grid upper envelopes before and after refinement are compared below, including the rotated positive-tail PSD/native-graph sensitivity subset. Every row compares the same fixed matrices; the refined stage uses additional paths only for the post-hoc selected subset, so final Monte Carlo precision differs across matrices. Matrix configurations retain equal weight regardless of their sketch-path count.

| scope | m | alpha_opt_max initial → final | alpha_opt_p95 initial → final | alpha_near5_p95 initial → final | cap95 initial → final |
| --- | --- | --- | --- | --- | --- |
| full_grid | 60 | 0.466667 → 0.466667 | 0.416667 → 0.416667 | 0.4 → 0.4 | 0.4 → 0.4 |
| full_grid | 96 | 0.458333 → 0.447917 | 0.40625 → 0.40625 | 0.385417 → 0.385417 | 0.385417 → 0.385417 |
| full_grid | 160 | 0.475 → 0.46875 | 0.42125 → 0.42125 | 0.40125 → 0.40125 | 0.43125 → 0.43125 |
| full_grid | 256 | 0.460938 → 0.460938 | 0.396094 → 0.396094 | 0.372656 → 0.372656 | 0.375 → 0.375 |
| positive_tail_psd | 60 | 0.45 → 0.45 | 0.4 → 0.4 | 0.4 → 0.4 | 0.4 → 0.4 |
| positive_tail_psd | 96 | 0.458333 → 0.447917 | 0.427083 → 0.427083 | 0.416667 → 0.416667 | 0.416667 → 0.416667 |
| positive_tail_psd | 160 | 0.475 → 0.46875 | 0.45625 → 0.45625 | 0.44375 → 0.44375 | 0.44375 → 0.44375 |
| positive_tail_psd | 256 | 0.460938 → 0.460938 | 0.417969 → 0.417969 | 0.394531 → 0.394531 | 0.394531 → 0.394531 |

`global_convergence_upper_envelopes.csv` preserves numerical initial values, final values, and changes for q*/m maxima, q*/m 95th percentiles, q_5%/m 95th percentiles, and exact integer 95%-coverage cap thresholds. These comparisons assess finite-sample envelope stability; they do not establish a population bound.

Matched held-out policy performance before and after refinement, pooled across budgets:

| method | matrix_budget_cases | initial_trained_ratio | final_trained_ratio | initial_saving_vs_standard_pct | final_saving_vs_standard_pct | saving_change_percentage_points |
| --- | --- | --- | --- | --- | --- | --- |
| fixed_03pct | 744 | NA | NA | -1.22004 | -1.22742 | -0.00737992 |
| fixed_05pct | 744 | NA | NA | 6.92049 | 6.91558 | -0.00490804 |
| fixed_10pct | 744 | NA | NA | 18.1705 | 18.1694 | -0.00116098 |
| fixed_15pct | 744 | NA | NA | 22.0685 | 22.0704 | 0.00188912 |
| fixed_20pct | 744 | NA | NA | 21.8616 | 21.8648 | 0.00312059 |
| fixed_25pct | 744 | NA | NA | 18.241 | 18.2448 | 0.00383877 |
| offline_tuned_group_holdout | 744 | 0.24 | 0.24 | 19.7875 | 19.7927 | 0.00525851 |
| oracle_fixed_matrix | 744 | NA | NA | 48.4284 | 48.4395 | 0.011057 |
| oracle_smallest_near5 | 744 | NA | NA | 47.6448 | 47.6545 | 0.00969933 |
| standard_m_over_3 | 744 | NA | NA | 3.9968e-13 | 0 | -3.9968e-13 |

`global_convergence_policy_comparison.csv` also supplies budget-specific and positive-tail-subset rows, actual mean MSE, and Frobenius-normalized mean MSE. The trained-ratio columns apply only to the learned common rule. The held-out matrix IDs are checked to be identical between stages; the common ratio is reselected using training-group data only. The refinement itself was chosen after viewing initial results, so this is sensitivity to additional sketch paths, not a new independent matrix-population validation.

Fresh extension paths independently evaluate the q chosen from the initial paths against standard Hutch++:

| m | matrix_budget_cases | independent_extension_paths_min | independent_extension_paths_max | mean_fresh_mse_at_initial_q | mean_fresh_mse_at_standard | mean_paired_difference_over_fro2 | cases_pointwise_95pct_upper_below_zero | cases_pointwise_95pct_lower_above_zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | 96 | 192 | 960 | 0.258056 | 0.644324 | -0.00327712 | 82 | 0 |
| 60 | 24 | 192 | 960 | 0.61936 | 1.38903 | -0.00900272 | 19 | 0 |
| 96 | 24 | 192 | 960 | 0.311251 | 0.699132 | -0.00293283 | 21 | 0 |
| 160 | 24 | 192 | 960 | 0.0995872 | 0.320082 | -0.00095137 | 21 | 0 |
| 256 | 24 | 192 | 960 | 0.00202479 | 0.169055 | -0.000221547 | 21 | 0 |

Here initial q is frozen before observing extension paths. The new-only paired mean difference therefore checks the expected risk of that **fixed initial allocation** against standard on the selected matrices, reducing the same-path selection optimism for this comparison. It is not an unbiased estimate of the unrestricted population oracle minimum. Rows reuse matrices across budgets; pointwise normal intervals are diagnostic and are not multiplicity-adjusted. Degenerate fresh-path zeros still cannot rule out rare unobserved range-capture failures. `convergence_fresh_path_summary.csv` supplies aggregate diagnostics, and `convergence_comparison.csv` retains each matrix-budget estimate and paired standard error. The additional `convergence_fresh_caps.csv`, when present, freezes both capped and unrestricted q choices on the initial paths and compares their MSE on independent extension paths; its comparator is the initial selected q, not the population unrestricted oracle, and its selected subset is not a population cap guarantee.

## Unsupported conclusions and remaining work

The sampled experiment does not establish a theoretical upper bound, a universal optimal fraction, monotonicity of q*/m, or a universally deployable fixed-q choice. The analytic rank-one control disproves universal small fractions for the Rademacher range sketches used here under rank-aware accounting. Neither this counterexample nor the numerical sweep establishes corresponding allocation conclusions for Gaussian-range Hutch++; that would require its own expectation and experiments. Broad synthetic coverage does not imply a random sample from all matrices. Limited Haar cases and the finite chosen graph grid limit generalization. The completed refinement is described above when its comparison file is present; unrefined cases and remaining unstable widths may benefit from further convergence checks. Exact-zero and tiny-risk cases need their numerical diagnostics interpreted separately from ordinary positive-risk comparisons. Nonparametric bootstrap does not detect unobserved rare failures; exact-low-rank sampled-zero optima remain unresolved. Optional real-world datasets are included only if actual completed checkpoints identify them; no real-data results are inferred. Predictive models, stronger family-balanced population summaries, and independent validation of selected oracle widths remain follow-up work.
