# Where does the power-law quarter-budget cap work?

Completed 19 October 2026. All planned numerical phases and independent source audits are complete. Five full-curve threshold comparisons remain scientifically unresolved; no experiment is left running.

The quarter-budget finding does **not** extend to all tested power-law spectra. Reducing the additive floor produces large, reproducible cap losses, including for strictly positive floors, Haar rotations and dimension 8192. The positive result survives at the tested floors .005 and .02, with the parameter and sampling scope below. There is no universal power-law cap theorem here.

## Frozen question and completed design

For each fixed matrix, we average the exact conditional fresh-coordinate-Rademacher MSE over coordinate-Rademacher range sketches:

\[
\widehat R_m(q)=\frac1N\sum_{s=1}^N
\frac{2\{\|P_{q,s}AP_{q,s}\|_F^2-\|\operatorname{diag}(P_{q,s}AP_{q,s})\|_2^2\}}
{m-q-r_{q,s}}.
\]

Here P=I−QQᵀ, r is the accepted numerical basis rank, and m−q−r is the fresh final-probe count. All spectra have λ₁=1. The smallest 5%-near-optimal width minimizes q subject to the mean risk being at most 1.05 times its unrestricted minimum.

The primary quantity is

\[
\widehat\Delta_{25}=
\frac{\min_{q\le\lfloor m/4\rfloor}\widehat R_m(q)}
{\min_{q\ \mathrm{feasible}}\widehat R_m(q)}-1.
\]

The cap .25 and tolerance .05 were frozen before the new mean curves were inspected. We minimize **after averaging**, retain the residual-probe denominator and accepted rank, and integrate final-probe randomness out exactly. This is an offline capped oracle, not a rule for selecting q in production.

The new spectrum is λ_i=η+(1−η)i^(−a), i=1,…,d. The balanced main experiment uses all five exponents {.5,.8,1.2,1.8,2.5} and six floors {0,10⁻⁶,10⁻⁴,.001,.005,.02} at d=512/double-Walsh, with two new orientation seeds per cell: 60 configurations. Selected endpoint checks add 16 d=512/Haar configurations and 16 d=2048/8192 double-Walsh configurations. Haar has two seeds per cell; each larger dimension has one. All 92 configurations use the seven budgets 60,96,128,160,192,208,256: 644 new matrix-budget cases.

These are 92 designed spectral configurations in **six independently seeded orientation blocks**. Eigenvectors are deliberately matched across spectra within a block; sketch streams differ between matrix IDs. The resulting counts are not 92 iid matrix draws or population coverage estimates. Exact configurations, decimal seeds and stage selections are saved in the manifests.

Every finite spectrum, including η=0, has positive eigenvalues. Thus η=0 is an **unshifted full-rank power spectrum**, not an exact low-rank control. The complete fixed planning domain is 2q<m: larger widths cannot leave a positive probe count on all full-rank sketch outcomes. Actual conditional risks still use m−q−r_q. All q=0,…,127 energies/ranks are saved, and every feasible integer is included separately for each budget. A favorable realized rank rejection does not retroactively expand the fixed-q oracle domain.

The initial screen completed 92×256=23,552 full paths. Sixteen prespecified-rule selections were extended to 1,024 paths, adding 12,288 independent paths while preserving their 256-path prefixes. Four distinct boundary-cell configurations were extended to 4,096, adding another 12,288 paths. The final total is **48,128 unique research paths**: 76 configurations at N=256, 12 at N=1024, and four at N=4096. All 112 materialized phase checkpoints verify. Refinement repeats the same matrices; it does not add matrix configurations. Initial common-precision and latest targeted-precision summaries remain separate.

## The measured scope of the cap

The common-N=256 screen gives the following finite-design summary. A failure is a **point estimate** above 5%; threshold-crossing uncertainty is retained separately, rather than turning these counts into confidence claims.

| Additive floor η | New configurations | Budget cases | Point failures at N=256 | Worst N=256 excess | Worst latest excess |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0, separately analyzed |18|126|70|187.07%|186.00%|
| 10⁻⁶ |18|126|70|177.43%|170.65%|
| 10⁻⁴ |10|70|34|60.76%|58.32%|
| .001 |10|70|9|14.93%|15.95%|
| .005 |18|126|0|1.950%|1.400%|
| .02 |18|126|0|0%|0%|

Different row counts arise from the endpoint design, not missing results. Intermediate floors/exponents were not extended to every dimension or orientation. “Latest” uses each configuration's longest checkpoint, with unequal targeted precision; it is not a uniformly converged maximum. Latest point-failure counts happen to equal the initial totals, although individual near-boundary classifications change. A zero **cap loss** means equal estimated minima; absolute MSE remains positive.

At η=.005, every one of the 18 new configurations admits a width inside the quarter cap within 5% at every budget. The most demanding newly refined configuration is d=512/double-Walsh,a=1.2,m=60: at N=1024 its estimated unrestricted MSE is .00216088546 and capped MSE .00219113924, a 1.400% excess, with a pointwise paired-bootstrap interval 1.161–1.722%. It selects q*=16, exceeding the cap 15, while the smallest 5%-near-optimal width is 14. This directly preserves the distinction between **q*≤m/4** and **near-optimal existence inside the cap**.

The 66 historical rotated-power configurations (55 exploratory and 11 previous validation) were reanalyzed at the three added budgets using their existing complete curves. All 66 still pass at all seven budgets; the largest historical estimated loss is 1.7863%. This is 462 reused matrix-budget cases, with no new old-matrix sketches or new validation matrices. Historical rows remain separate from the new stress grid.

At η=.02, the quarter cap contains the estimated global minimizer in all 126 new cases. At η=.005/.02, the endpoint results also pass for a=.5/2.5 under independently seeded Haar rotations at d=512 and double-Walsh rotations at d=2048/8192. This supports those measured endpoints, not all intermediate spectra in large dimensions or all possible orientations.

Small positive floors do not suffice. For example, the N=1024 d=512/double-Walsh, a=1.8, η=.001, m=60 case `b76701b734327487` has capped MSE 6.78809528×10⁻⁵ versus unrestricted 5.90546564×10⁻⁵, a 14.95% loss with interval 13.93–15.86%. Thus failure is not restricted to η=0 or an exact-rank pathology.

The refined unshifted a=2.5, d=512, m=256 configuration `5ceec4ea8662a986` loses 185.65%: q=64 gives 4.86421064×10⁻¹⁰ versus q=103 giving 1.70284395×10⁻¹⁰. Its interval is 184.74–186.82%. The absolute risks are small but numerically resolved; dense residual replay verifies the relevant energy calculations. At d=8192, the a=2.5 unshifted endpoint loses 159–164% across the seven budgets; with η=10⁻⁶ it still loses 79.70% at m=256. Haar endpoints show the same broad failure regime. The exact largest observed ratio remains a sample-grid statistic, not a converged universal envelope.

## Where the boundary changes

There is no single exponent cutoff. At η=.001, m=60, a=1.8 loses about 15%, while a=2.5 stays within 5% (worst N=256 loss 2.38%). At a=.5/.8 the tested main floor grid also remains within 5%. Changing the exponent changes where the additive floor becomes relevant; its effect is not monotone over this grid.

Larger budgets rescue some positive-floor cases. For a=2.5, η=10⁻⁴, d=512, both double-Walsh orientation seeds fail at m=128 in the initial screen (about 6.1% loss), but pass at m=160 (at most 1.24%) and have zero estimated cap loss at m=192/208/256. For a=1.8, η=.001, the demanding region is around m=60/96, while m=128 is already comfortably below 5%. The added budgets narrow these measured transitions; they do not locate an exact integer crossing or prove smooth/monotone behavior between measurements.

The a=1.2,η=.001 cases lie very close to 5% at several smaller budgets. Those cases receive explicit uncertainty labels. A small numerical change in a selected q or a point estimate just above/below 5% is not a distinct scientific regime. `measured_boundary_points.csv` records tested points; no interpolated floor threshold or fitted allocation law is supplied.

## Stability and numerical reliability

The preserved 54 V1 tests and 27 V3 tests pass. Independent numerical checks cover 127 matrix/path cases and 2,150 explicit dense residual prefixes, including all requested floor/exponent endpoints, Haar/double-Walsh orientations, rank-deficient sketches and scale changes. The largest energy error divided by squared Frobenius norm is 2.22×10⁻¹⁵; the largest relative energy error is 8.56×10⁻⁷. One actual steep/no-floor sweep path is also replayed against dense residuals at several widths. First/last canonical paths for all 92 matrices reproduce energies and ranks bitwise.

No production core/operator formula, absolute energy floor or MSE floor was introduced. The reused factory already accepts arbitrary η; the prior .005 value was a grid choice. The frozen design's mistaken parenthetical description is corrected transparently in `DESIGN_CLARIFICATION_001.md`. Existing cancellation diagnostics and verified fallbacks remain active. The initial screen exercised 2,823 fallbacks; every saved initial rank equals q and no saved energy is zero. All 644 initial oracle ratios are therefore positive-reference comparisons.

At common N=256, the largest single recorded path contributes at most 1.145% of a selected cap/oracle risk sum; the five largest contribute at most 4.516%. The large cap failures are not driven by one observed catastrophic path. This does not exclude unseen rare failures, and bootstrap intervals cannot establish their absence.

Full-curve intervals use 200 paired sketch-path bootstrap resamples, reoptimizing both minima. Separate first-half choices are evaluated unchanged on the fresh second half. At N=1024, the unshifted a=2.5,m=256 fixed-width excess is 184.86% on 512 fresh paths, interval 183.46–186.42%; the η=.005,a=1.2,m=60 comparison is 1.267%, interval .860–1.733%. Earlier N=256 choices are also tested on the 768 newly appended paths. A fresh reference is a training-selected unrestricted width, **not** the unknown population oracle, so its ratio and the reoptimized sample-oracle ratio have different meanings.

The final N=4096 check resolves a=1.8, η=.001, m=96 for seed0 (`31fbe63384c42ca2`): capped MSE 1.80908076×10⁻⁵ versus unrestricted 1.71273451×10⁻⁵, a 5.625% loss (5.442–5.849%). Fixed choices on 2,048 fresh paths lose 5.797% (5.507–6.136%). The N=1024 choices, held fixed on all 3,072 added paths, also give a positive 5%-excess margin. The a=2.5,η=10⁻⁴ case remains above 5% at m=128 and below 5% at m=160 after refinement and independent-path checks.

The following **full-curve** pointwise intervals still overlap 5%. All are d=512/double-Walsh,a=1.2,η=.001. These labels remain unresolved even where the point estimate is just above or below the threshold.

| Orientation seed | Budget m | Paths N | Estimated loss | Paired-bootstrap interval |
| --- | ---: | ---: | ---: | ---: |
| 0 (`6acc62f1c1a57109`) |60|1024|4.661%|4.214–5.094%|
| 0 |128|1024|5.041%|4.820–5.278%|
| 1 (`bd566e79489d95e6`) |60|4096|5.005%|4.768–5.265%|
| 1 |96|4096|5.143%|4.978–5.291%|
| 1 |128|4096|5.035%|4.920–5.141%|

Two additional N=256 a=1.2 configurations have uncertain **fresh-half fixed-width** comparisons at m=60 (η=0 and 10⁻⁴): `5e92f1ca75aaa02f` and `bd98aac54dc89d3e`. They remain in the separate split diagnostics, not silently recategorized as resolved. `UNRESOLVED_THRESHOLD_CASES.csv` lists all five full-curve and seven fresh-half overlaps. The frozen resource/cell-diversity rules selected 16 of 18 initial refinement candidates and four of 10 precision candidates, leaving two and six deferred respectively. The latter include the alternate-seed .001/a1.2 configuration `6acc62f1c1a57109`. All decisions are saved; no unplanned repetitions were chosen to force a threshold classification.

Across the 112 selected N=256→1024 budget comparisons, 79 estimated q* values are unchanged; across 28 N=1024→4096 comparisons, 23 are unchanged. Every shift is at most one column. These are nested, selectively refined estimates, not independent convergence replicates; the near5% ambiguity above remains despite this width stability.

The three experiment phases used four local CPU workers, with the largest dimension matrix-free. Their perf-counter durations total 39.54 minutes; maximum recorded **per-worker** RSS is 325 MB. The UTC phase intervals total 3h40m, and the first-to-last span is 5h11m, including a recorded initial UTC/perf-clock discrepancy and time between stages. Its physical cause is unverified. The counter total is neither the actual UTC duration nor aggregate worker CPU time. `EXECUTION.md`, `ENVIRONMENT.json` and `COMPLETE_SOURCES_MANIFEST.json` record both clocks, exact runtime versions, configured thread limits and checkpoint counts. No cluster/GPU allocation was assumed.

## What the evidence supports

The useful positive statement remains conditional: **for the specified .005/.02-floor configurations and seven tested budgets, every tested configuration admits a quarter-capped allocation whose estimated expected MSE is within 5% of its unrestricted estimated optimum.** The new low-floor experiments reject the broader claim across the tested power-law family. Merely assuming positive eigenvalues or a positive additive floor is insufficient.

The most useful next structural question concerns the joint influence of floor size, decay, dimension and budget on the expected off-diagonal residual-risk curve. The floor-crossing scale and tail-energy diagnostics are saved for later study, but neither was fitted into a rule or assumed to explain the outcome. Any eventual conditional result must retain the probe denominator and the coordinate-dependent Rademacher energy.

Unsupported conclusions include a universal q*/m upper bound, a continuous critical floor, monotonicity in exponent or budget, arbitrary eigenvector orientations, larger dimensions/budgets, and exact population near-optimality inferred from finite sketches. Near-boundary cases may remain unresolved after refinement. The study develops no adaptive controller, new estimator, fixed-q production policy or proof.

## Reproducible outputs

`README.md` and `EXECUTION.md` give commands and the artifact map. The immutable hypothesis/grid/selection manifests preserve exact seeds and all copied-prefix checks. `final_analysis/` contains every feasible-q mean/SE curve, actual-MSE/capped-loss cases, common-versus-targeted summaries, fresh-half and added-path comparisons, stage stability, eligibility/deferred decisions and offline spectral diagnostics. Five figures have PDF/SVG/PNG exports, source CSVs and detailed captions: the floor/budget map, endpoint generalization, complete MSE curves, precision/fresh-path checks, and budget trajectories distinguishing q* from $q_{5\%}$. Independent audit records preserve 553 checked V1/V2 source/deliverable hashes; none of those prior results were overwritten.
