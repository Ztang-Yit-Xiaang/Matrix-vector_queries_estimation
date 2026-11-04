# Fresh validation of the 17% fixed sketch allocation

The frozen primary comparison is inconclusive: its matrix-bootstrap interval includes zero.

The design was frozen before validation outcomes: 96 fresh matrices, 12 familiar families, 48 matrices at each of d=512 and d=1024, 128 paired sketch paths per matrix, and budgets 60, 96, 160, 256. Only the 12 requested policy-budget combinations were exported and compared: 17%, 24% and exact equal thirds at four budgets. These are 384 fresh matrix-budget cases, distinct from the old 744 inspected cases. Because the generator mixture differs, percentage improvements here are not directly compared numerically with the old aggregate. The presentation was not edited.

## Metric and primary comparison

For each matrix A and sketch path, let P=I−QQᵀ and ell=m−q−r. Independent coordinate-Rademacher final probes give exact conditional MSE 2||offdiag(PAP)||F²/ell. The primary value divides this by ||A||F², averages 128 sketch paths, then weights all 96 matrices and all four budgets equally. Final-probe noise is analytically integrated. Lower is better.

17% minus 24%: **-6.68925e-05**, 95% paired matrix-bootstrap interval **[-0.000255072, 0.000124183]**. The ratio of aggregate means is **0.989782**, interval [0.96364, 1.02075], a -1.02% change.

The ratio above is mean(normalized MSE for policy A) / mean(normalized MSE for policy B). It is **not** the average of matrix-budget ratios. Casewise ratios describe individual harms and wins; they do not define the primary aggregate.

| Comparison | Mean A | Mean B | Difference A−B [95% interval] | Aggregate ratio [95% interval] | A wins / losses / ties |
|---|---:|---:|---|---|---:|
| 17% vs 24% | 0.00647985 | 0.00654674 | -6.68925e-05 [-0.000255072, 0.000124183] | 0.989782 [0.96364, 1.02075] | 240 / 144 / 0 |
| 17% vs Equal thirds | 0.00647985 | 0.00815642 | -0.00167656 [-0.00221782, -0.00112918] | 0.794448 [0.755105, 0.843099] | 267 / 117 / 0 |
| 24% vs Equal thirds | 0.00654674 | 0.00815642 | -0.00160967 [-0.00197342, -0.00124507] | 0.80265 [0.781996, 0.827252] | 289 / 95 / 0 |

The equal-thirds comparisons are secondary; they do not decide 17% versus 24%. Counts use finite-path case means; ties mean exact floating equality.

![Overall and budget comparison](figures/primary_budget_comparison.png)

## Budget and family breakdowns — exploratory

All subgroup intervals are pointwise and exploratory, without multiplicity correction. Full differences, policy means, intervals and win/loss counts are in comparisons.csv and policy_summary.csv.

| Budget m | 17% / 24% aggregate ratio [95% interval] | 17% wins / losses / ties | Losses >5% |
|---:|---|---:|---:|
| 60 | 0.97128 [0.939619, 1.00702] | 60 / 36 / 0 | 30 |
| 96 | 0.99362 [0.955518, 1.04285] | 59 / 37 / 0 | 32 |
| 160 | 1.06123 [1.01884, 1.1153] | 61 / 35 / 0 | 35 |
| 256 | 1.03892 [0.97575, 1.10216] | 60 / 36 / 0 | 35 |

| Family | 17% / 24% | 17% / thirds | 24% / thirds | 17% wins / losses / ties vs 24% |
|---|---:|---:|---:|---:|
| nearly_flat | 0.572919 | 0.266694 | 0.465501 | 32 / 0 / 0 |
| step | 0.956691 | 0.785158 | 0.820702 | 17 / 15 / 0 |
| exp | 1.08539 | 1.01032 | 0.930843 | 6 / 26 / 0 |
| power | 1.01189 | 0.788681 | 0.779411 | 17 / 15 / 0 |
| smooth_knee | 1.04769 | 0.982582 | 0.937856 | 9 / 23 / 0 |
| two_step | 1.02493 | 0.892508 | 0.870803 | 9 / 23 / 0 |
| nearly_low_rank | 5.66004 | 21187.7 | 3743.38 | 22 / 10 / 0 |
| signed_power | 0.84797 | 0.575822 | 0.679059 | 32 / 0 / 0 |
| signed_step | 1.10859 | 1.084 | 0.977817 | 14 / 18 / 0 |
| graph_er | 0.740719 | 0.435398 | 0.587805 | 32 / 0 / 0 |
| graph_block | 0.744085 | 0.439764 | 0.591013 | 32 / 0 / 0 |
| graph_hub | 1.04325 | 0.811555 | 0.777907 | 18 / 14 / 0 |

![Family comparison](figures/family_comparison.png)

## Where 17% is worse

17% loses on **144 of 384** matrix-budget cases; **132** have a case mean more than 5% above 24%. The full cases are ranked separately by normalized absolute harm and relative ratio in cases_ranked_absolute_harm.csv and cases_ranked_relative_harm.csv. Large ratios on tiny risks need different practical interpretation from large absolute harm.

| Matrix ID | Family | d | m | Head rank / parameter | Tail floor | 17%−24% normalized MSE | Case ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| acfa2cde1cab1906044f | nearly_low_rank | 1024 | 60 | 14 | 0.000666998 | 0.0139285 | 55.1049 |
| e2e986d393356511dc22 | nearly_low_rank | 1024 | 60 | 15 | 0.000406429 | 0.0123784 | 3.97566 |
| 5036ec6a7186b68c91c1 | nearly_low_rank | 512 | 60 | 13 | 0.00031672 | 0.0114225 | 16130.2 |
| 2beecc728d72f06431de | nearly_low_rank | 1024 | 60 | 16 | 0.000106726 | 0.0108235 | 2.3909 |
| 55850eac29881b6b54f0 | nearly_low_rank | 512 | 60 | 12 | 0.000253143 | 0.00826543 | 1.02867e+06 |

![Individual losses](figures/case_harm.png)

## Uncertainty and Monte Carlo precision

The frozen 10,000-replicate paired percentile bootstrap resamples four whole matrices with replacement within each of 24 fixed family-by-dimension strata. Every selected matrix retains all budgets, policies and its 128-path means. The independent matrix count is 96, not 384 cases or 12,288 paths. Families are fixed design strata; this does not infer to unseen families. With only four matrices per cell, these are approximate mixture-sampling intervals, not guaranteed-coverage bounds. Finite-path variability is already present in the matrix means and no second path bootstrap is added.

Conditional on these exact matrices, averaging each intact paired path contrast across budgets gives SE_MC=8.92409e-07, with the normal-approximation diagnostic interval [-6.86416e-05, -6.51434e-05]. First 64 / second 64 path differences are -6.61979e-05 / -6.75871e-05; corresponding aggregate ratios are 0.989889 / 0.989676.

The mean summed numerical envelope for the primary contrast is 2.09493e-14; this is a numerical diagnostic, not a confidence interval. The largest case relative Monte Carlo SE among the three policies is 0.62225. The largest one-path and top-five shares of any case’s risk sum are 56.14% and 93.57%. Full case and matrix precision diagnostics are saved.

Near-low-rank cases are a material precision limitation: the largest case relative Monte Carlo SE is 45.89% for 17% and 62.23% for 24%. Their risk can concentrate in a few paths. Very large relative harm ratios with small reference risks are therefore uncertain and must not be treated as precise headline effects.

Neither normal intervals, bootstrap intervals nor split-half agreement can reveal rare capture failures absent from all sampled paths. The old exact rank-one control demonstrates this limitation. No path count was increased, case removed or policy changed after outcomes.

## Query and numerical checks

All selected rows satisfy 0≤r≤q, ell=m−q−r>0, and q+r+ell=m. Independent-final executable diagnostics cover the first 16 paths on every matrix: 18,432 estimator runs and 2,635,776 oracle products. Their realized squared errors are saved as diagnostics and never replace the primary conditional-MSE metric. These paired budgets/policies are not independent repetitions.

The separate shared offline evaluator used 2,113,536 physical oracle products, including symmetry checks and any energy-recomputation products. Main-study execution used 4,749,312 products. Separately charged numerical audits used 36,652 products; the complete recorded study plus audits used 4,785,964. CHECKS.json records their separate ledger. These offline products are not labelled budget-m estimator runs. Rejected/unused sketch attempts are retained in offline_query_ledger.csv. Maximum orthogonality error is 1.86561e-14. All matrix fingerprints are distinct; frozen source hashes are checked before analysis. Numerical checks and independent audits are documented separately.

## Scope and assessment

Validation covers new matrices and seeds from 12 familiar generator families, with independently drawn parameters and double-Walsh rotations or native random graphs. Some parameter support and d=1024 extend the original grid; this is not a new-family or fully disjoint-region validation. The equal-family/equal-dimension mixture differs from the old held-out mixture. No claim covers all matrices, the omitted d=2048/8192 or other orientations, exact low rank/tiny-tail extremes, real data, or all published Hutch++ variants. No per-matrix selection, checking, adaptation or confidence certificate was tested.

Changing the presentation’s fixed-allocation recommendation to 17% is **not justified** by this validation.

The presentation remains unchanged. Reproduction, source CSVs and figure exports are described in README.md.
