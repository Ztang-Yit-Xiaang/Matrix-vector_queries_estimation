# Empirical upper bounds for Hutch++ sketch allocation

19 October 2026 · V2 continuation of the preserved V1 experiment

**A small common sketch-ratio cap is insufficient across the tested families.** The four primary budgets retain an observed maximum estimated optimum of 0.46875, but a targeted intermediate-budget check reaches 102/208 = **0.490385**. A useful restricted result survives: a quarter-budget capped oracle stays within 5% of estimated optimal MSE for all 55 original rotated power-law matrices and all 11 independently seeded validation matrices. An absolute-width-19 candidate for rank-eight nearly-low-rank matrices passes six new small-dimensional cases but fails a fresh-path check at dimension 8192. These are finite-design empirical results, not theoretical bounds.

## Evidence, objective and numerical validation

The original 433 fixed matrices, 35 spectral/graph groups, 1,732 primary matrix-budget cases and 36,160 full sketch paths were independently reconstructed from checkpoints. Every reported risk curve, feasible width, rank-aware denominator, optimum, integer cap and original policy result passes reconstruction. All 442 audited original scientific inputs, including 433 checkpoints, retain their initial hashes.

V2 adds **58 new fixed matrices**, in 18 spectral/graph groups, with 1,024 full sketch paths each. Thirteen existing matrices were extended to 1,024 paths, adding 12,096 paths without increasing the matrix count. The longest completed full checkpoints therefore contain **107,648 paths on 491 distinct matrices**. The analysis retains separate frozen-exploratory (433), refined-exploratory (433) and new-seed-validation (58) partitions. Their 924 table entries are not 924 distinct matrices. New seeds target difficult parameters; they do not reproduce the original grid's family weights.

All primary curves use coordinate-Rademacher range sketches and integrate out independent fresh coordinate-Rademacher final probes:

\[
\widehat R_{A,m}(q)=\frac1N\sum_{s=1}^N
\frac{2E_R(Q_{q,s})}{m-q-r_{q,s}},\qquad
E_R(Q)=\|PAP\|_F^2-\|\operatorname{diag}(PAP)\|_2^2.
\]

The expectation is estimated **before** minimizing. The denominator is applied separately on every path. Attempted width, accepted numerical rank and fresh-probe count remain distinct. A fixed width is planned using `q+min(q, known rank bound)<m`; it is not made feasible by observing fortuitous rank rejection. All feasible integers, including zero, are retained in full-curve studies. Full-rank cases use q≤floor((m−1)/2); exact-rank controls use their known rank bounds. No Gaussian-range study or online allocation algorithm was performed.

The audited matrix-free evaluator, operators and numerical thresholds were reused unchanged. The 54 original automated tests were rerun; all **168 V2 tests** pass (`validation/final_v2_tests.xml`), including a completed-stage resume regression. Additional evidence includes 29 independent dense/reference cases, 16 difficult tiny-tail prefix/full/dense checks, exact rank-one calculations, complete checkpoint/seed/query-ledger verification, and independent statistical-table audits. The rank-tolerance diagnostic covers 160 path/factor records and 160 budget-mean selections: factors 0.5–128 alter 22 curves/rank records only at a tail of 10^-14; no selected width changes in that small four-path diagnostic. This is a numerical-resolution check, not Monte Carlo convergence evidence. The tested tails 10^-10 and 10^-5, as well as the exact-zero tail, were unchanged across these factors.

There is no absolute MSE floor. Primary near-tie selection uses a relative tolerance of 64 machine epsilons; zero minima require zero estimated risk. Structural zeros are distinguished from sampled zeros. Cancellation is handled by the existing scale-dependent diagnostic and verified fallback rather than silently clipping substantial negative energies. Exact uint64 matrix seeds are exported as decimal strings; original JSON manifests and the supplemental exact-seed ledger resolve ancillary rounded fields in older CSV exports.

## Q1 and Q3: observed envelopes and near-optimal caps

The following are **refined exploratory estimates** for 433 configurations at each primary budget. Descriptive quantiles use interpolation. The minimum observed fraction is zero at every budget.

| m | Median q*/m | 75th | 90th | 95th | 99th | Maximum | Maximum q* |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | .08333 | .25000 | .36667 | .41667 | .45000 | .46667 | 28 |
| 96 | .12500 | .28125 | .37500 | .40625 | .43750 | .44792 | 43 |
| 160 | .13125 | .28125 | .36875 | .42125 | .46250 | **.46875** | 75 |
| 256 | .12891 | .25000 | .35938 | .39609 | .45578 | .46094 | 118 |

For tolerance ε, qε is the smallest width with estimated mean MSE at most (1+ε) times the estimated minimum. A 95%-coverage cap uses the **ceil(.95 n)-th integer qε**, rather than rounding an interpolated percentile. At n=433 the required count is 412.

| m | 1% tolerance: cap q (q/m) | 5% tolerance: cap q (q/m) | 10% tolerance: cap q (q/m) | Covered at 5% |
| ---: | ---: | ---: | ---: | ---: |
| 60 | 25 (.416667) | 24 (.400000) | 24 (.400000) | 417/433 |
| 96 | 38 (.395833) | 37 (.385417) | 36 (.375000) | 414/433 |
| 160 | 70 (.437500) | 69 (.431250) | 68 (.425000) | 413/433 |
| 256 | 99 (.386719) | 96 (.375000) | 92 (.359375) | 414/433 |

Eleven exact-low-rank configurations have nonstructural sampled-zero minima, hence 44 unresolved primary-budget population optima. Excluding them leaves the 5%-tolerance cap widths and observed maxima unchanged on the remaining 422 matrices; the remaining estimates are still not certified population optima. The analytic counterexample below is never included in these quantiles.

A one-third **capped oracle** reaches only 89.84%, 86.84%, 88.68% and 90.99% coverage within 5% at the four budgets. Its mean excess MSE divided by each matrix's Frobenius norm squared is respectively 1.735e−4, 7.244e−5, 1.949e−4 and 6.602e−5. A quarter-budget cap covers only 75–81% of the full grid. Even allowing 10% MSE loss does not produce a global 95%-coverage threshold below one third. Actual raw risks, guarded relative losses, absolute differences and normalized losses are retained in `cap_cases.csv` and `cap_summary.csv`; zero-denominator ratios are not averaged as finite numbers.

These caps establish the existence of an appropriate offline width **inside** the allowed range. They neither prescribe that width nor represent a fixed allocation policy.

## Q2: family restrictions substantially change the answer

The spectral rows below exclude coordinate-aligned cases, whose q=0 Rademacher risk is structurally zero. Counts are fixed matrix configurations, not sketch trials. Width sequences follow budgets 60/96/160/256.

| Rotated PSD family | n | Maximum q*/m at the four budgets | Integer 95%-coverage q5% caps |
| --- | ---: | --- | --- |
| Step spectrum | 88 | .433 / .448 / .469 / .461 | 24 / 41 / 74 / 114 |
| Nearly low rank, k=8 | 22 | .317 / .208 / .131 / .082 | 17 / 18 / 19 / 19 |
| Exponential | 44 | .400 / .417 / .400 / .418 | 23 / 37 / 59 / 101 |
| Power law | 55 | .283 / .271 / .250 / .223 | 14 / 21 / 32 / 43 |
| Smooth knee | 22 | .433 / .406 / .463 / .398 | 26 / 37 / 73 / 94 |
| Two step | 22 | .350 / .448 / .388 / .375 | 16 / 41 / 56 / 79 |

The 264 rotated strictly positive-tail PSD spectral matrices still require 5%-tolerance 95%-coverage caps .400000/.416667/.450000/.394531. Thus **positivity of the tail alone does not support a small cap on this grid**. Family parameters are stratified in their own units: a step rank is not pooled numerically with a power exponent. Dimension, orientation, parameter and tail strata and their matrix/group counts are in the analysis CSVs.

Flat/nearly-flat controls have estimated q*=0. Among native graphs, the original ER-like, block and path matrices also select zero, stars select one, and hubs can select up to 48. A zero optimal width does not imply zero MSE. Signed matrices are secondary controls; their step controls give the global m=60 maximum. The exact-low-rank row in Figure 2 is explicitly marked population-unresolved.

### Frozen rules tested on new matrices

Caps and simple rules were frozen from V1 before inspecting new risk means. Nothing was retuned on validation data.

| Frozen restriction, 5% MSE tolerance | New matrices | m=60 | m=96 | m=160 | m=256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Family 95%-coverage cap | 58 | 55/58 | 57/58 | 58/58 | 58/58 |
| Family maximum observed q5% | 58 | 58/58 | 57/58 | 58/58 | 58/58 |
| Power-law q≤floor(m/4) | 11 | 11/11 | 11/11 | 11/11 | 11/11 |
| Nearly-low-rank k8 q≤19, d=512 | 6 | 6/6 | 6/6 | 6/6 | 6/6 |

The power family uses the **additive-floor** spectrum λ_i=.005+.995 i^(−a), i=1,...,d, with original a∈{.5,.8,1.2,1.8,2.5}, d∈{512,2048,8192}, Walsh, randomized double-Walsh, and feasible d512 Haar orientations. The 11 new matrices cover a∈{.8,1.2,1.8}, d512/2048, double-Walsh orientation and independent matrix seeds. The quarter cap covers all 55 original matrices and all 11 new ones at all four primary budgets; its worst new full-sample excess is **1.6644%**. This does not assert q*≤m/4: q*/m reaches .28333 in this very family.

An independently declared split selects unrestricted and capped widths on the first 512 paths, then evaluates those fixed choices on the last 512. The worst fresh-half power excess is 2.1205%; all 44 paired 5%-excess normal diagnostic intervals have upper endpoints below zero. These diagnostics compare against a training-selected unrestricted width, not the unknown population oracle; intervals are not simultaneous certificates and cannot discover unseen tail events.

Three new two-step k8 seeds miss the m=60 family-95 cap q=16, with full-sample excess 5.39–5.94%. A new hub graph at m=96 misses even the old family-maximum near-optimal cap q=0: MSE 150.041667 versus estimated oracle 139.603503, a 7.477% excess. Its fresh-half paired interval also shows a loss above 5%. These are actual transport failures, not excluded outliers. The targeted parameter mix does not estimate an iid family-population failure rate.

## Q4: precision, rare events and unresolved transport

Across the 13 full-curve refinements (52 primary matrix-budget cases), estimated q* changes in 17 cases, by at most two columns. q5% changes in nine, by at most one; q1% changes by at most two and q10% by at most one. All four global integer cap thresholds and observed primary-budget maxima remain unchanged. Stable aggregate envelopes do not establish precision for every MSE magnitude.

Four fresh d512 tiny-tail diagnostics were extended through N=256, 1024, 4096 and 16384 as nested milestones of streams disjoint from the previous experiments. At N=16384, their m256 local optimum and local q5% are all 10, with mean MSE 8.29–8.33e−12. At q=8, means remain 4.34–5.65e−6, relative standard errors 25–28%, and the five largest losses contribute 44–51% of each mean. At N=4096 those shares were 89–96%. Dense checks on difficult paths verify genuine poor dominant-subspace capture even when accepted rank is eight. These partial q≤24 curves support local comparisons, not unrestricted or population-optimality claims. The earlier separate 16,384-path diagnostic is reused in Figure 3 rather than rerun.

The frozen absolute-width-19 rule was derived from the maximum original q5% across rank-eight tails 10^-3 and 10^-5. Its six new d512 cases pass, but a fresh d8192/tail10^-3 diagnostic changes the assessment. The initial N=1024 point excess was 6.260%, with uncertainty crossing 5%, so a follow-up precision decision extended the same fresh stream to **N=4096** under the planned maximum, without changing the widths. At m256 the best mean over the entire capped domain q≤19 is q19: MSE **2.770934e−7**, versus **2.605202e−7** at the previously fixed V1 q21, a **6.362% excess**. The 10,000-draw paired-bootstrap ratio interval is **[5.478%,7.355%]**; the paired 5%-excess mean is 3.547e−9, SE 1.244e−9, with normal diagnostic interval [1.110e−9,5.985e−9]. Both observed-path diagnostics support a failure beyond 5%. They are staged precision diagnostics, not simultaneous or sequentially valid certificates, and do not eliminate unseen-tail uncertainty.

This comparison does not need the unknown unrestricted oracle: an already fixed feasible q21 is better by more than the tolerance in the estimated curves, so a still better unrestricted choice would only increase the cap's loss. All cap widths were evaluated locally, and q19 remained their sample minimizer. The local result stays out of full-curve global tables. One failure among 22 original matrices alone does not disprove 95% empirical coverage, but it defeats the uniform all-configurations candidate. A post-hoc q20 cap would lose 2.283% against q21 here; that observation is descriptive and has not been independently validated as a replacement rule.

## Q5 and Q6: budget dependence has distinct regimes

There is no general monotone decrease in q*/m: from m60 to m256, it decreases in 185/433 refined-grid matrices, increases in 130, and remains unchanged in 118. The following independently refined examples illustrate different behavior:

| Fixed matrix | Estimated q* at m=60/96/160/256 | Interpretation |
| --- | --- | --- |
| Step k8, d512, double-Walsh | 17 / 18 / 18 / 18 | Nearly stable absolute width; fraction decreases |
| Power a=.8, d512, Walsh | 13 / 22 / 37 / 56 | Approximately proportional growth over these budgets |
| Step k96, d512, double-Walsh | 0 / 0 / 0 / 112 | Abrupt change when head capture becomes worthwhile |

For the last matrix, intermediate budgets reuse the same 1,024 energy paths. Estimated q*=0 through m194, then q*=95 at m195. All 200 paired-bootstrap first switches occur at 195, compared with a 194/195 ambiguity in the original 64 paths. On the independent 960-path extension, the old fixed q95 beats q0 at m195 by .084660 MSE (paired SE .004079). At m208, q*=102, q5%=101, so their ratios are **.490385 and .485577**. The paired-bootstrap q* interval is [101,102]. This exceeds the original four-budget maximum; neither scanned maximum bounds untested budgets. Feasibility of q96 at m193 does not imply that it is already optimal.

Descriptive default labels among 264 rotated positive-tail PSD matrices are 95 abrupt transitions, 29 stable-width, 14 approximately proportional, 11 observed-zero-width and 115 mixed/other. Definitions, threshold sensitivity and bootstrap label frequencies are supplied; these are heuristic descriptions, not inferred mathematical classes. Spectral head size relative to the available budget explains the most striking transitions; dimension/tail mass changes the oversampling needed. Eigenvector orientation affects off-diagonal risk and rare capture events. Stable rank or effective rank alone does not resolve these differences. Those spectral features are offline diagnostics, not quantities provided cheaply by the production oracle.

For deterministic accepted rank r_q=q, a larger width with lower residual energy gains relative to a smaller width as m grows because its denominator penalty relaxes; this explains why absolute preferred width can increase while its fraction falls between jumps. The saved mathematical audit scopes this observation carefully: Rademacher sketches are not guaranteed full rank on every population outcome, so it is not silently promoted to a general population theorem.

## Q7: defensible conclusion and next theoretical question

The strongest positive empirical candidate is a **5%-near-optimal quarter-budget cap for the specified floor-shifted power-law grid**, supported by unchanged frozen-rule tests and independent new-seed/fresh-path checks. Its precise count is 55 exploratory matrices and 11 selected validation matrices, at m∈{60,96,160,256}. Broader exponents, intermediate budgets, arbitrary orientations, other tail levels and population guarantees remain untested. The absolute-width-19 nearly-low-rank candidate needs the large-dimensional qualification above; it must not be presented as uniformly validated.

The strongest negative result is that one small common cap does not characterize the tested families. Step-head transitions can require nearly half the production budget even for near-optimal MSE. Exact low-rank coordinate-Rademacher failures are more extreme: for A=uuᵀ with u=(e1+e2)/sqrt(2), each column misses with probability 1/2. Failure has rank zero and risk 1/(m−q), while capture has zero risk. Therefore R(q)=2^(−q)/(m−q), feasible q=0,...,m−2, and **q*=q1%=q5%=q10%=m−2**. The preceding risk is 4/3 times the minimum. This separate analytic control refutes a universal small fractional cap under the stated sketch law and rank-aware accounting.

A promising theoretical target is a near-optimal **existence** result conditioned on a specific spectral family, tail scale and orientation/sketch distribution, incorporating capture-failure probabilities and the residual-probe denominator. For power spectra, the near-optimal width appears more amenable than an exact argmin bound. For fixed spectral heads, a bound in head size plus oversampling may better describe the declining-fraction regime, while explicitly accounting for budget thresholds. Strict tail positivity by itself, or a fit to the observed maximum, is insufficient justification.

## Deliverables and execution record

All principal CSVs are in `final_analysis/`; `ANALYSIS_API.md` defines schemas. The directly named exports `family_empirical_upper_bounds.csv` and `near_optimal_cap_statistics.csv` provide family strata and all integer-cap thresholds. Family/orientation/dimension/parameter summaries include counts and do not pool unrelated parameters. `partial_prefix_diagnostic/` retains **73,728 new local paths**, milestones, path concentration, fixed-width paired comparisons and separate scope flags; the old focused 16,384 paths remain separate. `audit/independent_path_validation/` preserves the frozen split. Exact matrix/path seeds and resumable checkpoints are retained alongside manifests.

Five inspected figures, each with source CSV, editable PDF/SVG and PNG preview, are in `figures/`: upper envelope, family comparison, MSE curves, cap loss/coverage and budget trajectories. `CAPTIONS.md` defines all counts, intervals and scope. Figure 1 and family summary tables use only the four primary budgets; Figure 5 separately shows the targeted transition.

Measured elapsed wall times on the local CPU were 26.41 minutes for 58 new full-curve matrices, 6.29 minutes for 13 continuations, 6.37 minutes for the initial-plus-16k local diagnostics, and another 4.12 minutes for the large-dimension precision extension: approximately **43.19 minutes of experiment-stage wall time**. New full-curve workers peaked at 321 MB resident memory; the tiny-tail precision phase reached 490 MB in one worker. The isolated benchmark was optimistic about parallel speedup; the actual times replace that projection. No MSI login-node computation or assumed GPU/scheduler was used. All planned stages are complete, with verified prefixes and final status in `COMPLETE_SOURCES_MANIFEST.json`. Original results, seeds and scientific files remain preserved. No full original sweep, new adaptive estimator, real-data result or Gaussian experiment is claimed.
