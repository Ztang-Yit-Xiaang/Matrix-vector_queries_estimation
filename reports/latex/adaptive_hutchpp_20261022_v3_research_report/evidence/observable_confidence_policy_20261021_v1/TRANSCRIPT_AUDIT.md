# Observable certificate: transcript and acceptance audit

Date: 2026-10-21. Status: valid under the stated exact-arithmetic assumptions; standalone numerical implementation and tiny validation only. No independent production confidence-policy experiment was run. Historical reports, slides, configurations and raw experiment outputs were not changed.

The audited mathematical source is `deliverables/Delta_Upper_Bound_20261021/main.tex`, SHA-256 `4b11f2955272b9892089e0435b00b28d75df8edd58510b737c3f3929317d3631`. The target here is its theorem titled **Fully observable upper bound**, using ordinary sample variances with divisor `s−1`; the disjoint-pair statistic is a different estimator.

## Verdict

The specified observable bound can be evaluated from a full checking transcript, without a supplied norm prior or additional matrix–vector queries beyond the common checks, provided the cached bases and their already-paid images are retained. The historical scalar CSV does not contain that full transcript.

More strongly, its calibrated strict rule `U < 0` cannot accept on **any** PSD checking transcript at any of the 16 declared `(qa,s)` combinations. This follows from a deterministic inequality and the actual rank-aware counts, rather than a failed numerical attempt to reconstruct missing data. The minimum positive lower coefficient across the grid is **0.1788217413**. When the observed baseline product norms are all zero, `U=0` and the strict rule abstains. A rule that accepts `U<=0` has a different zero-transcript boundary and must not be silently substituted.

The development cost screen also finds no complete-roster ideal-paid headroom among the 16 alternatives. That is a separate finite-roster cost finding. Neither result establishes a universal impossibility for all confidence methods, matrices, budgets or allocations.

## Information actually saved

Code discovery used the indexed `hutchpp-checking-repayment-v1` graph before inspecting the numerical helpers. `run_independent.common_forms` computes `AG`, `BG` and `ABG`, then returns only scalar quadratic forms. `run_path` reduces the checking forms to two sample variances per repetition before writing historical `run/repetitions.csv.gz`.

The historical repetition CSV saves checking/final/sketch seeds, paired checking sample variances, decisions, fresh-final estimates and squared errors, and explicitly offline exact-risk columns. It saves neither each individual checking quadratic form nor `||H0 g_i||²`, `H0 g_i`, `Ag_i`, or the cached basis arrays. The historical path field named `check_forms_sha256` is a hash of the generated **checking sign array**, not a saved checking-product or norm array. A hash is not a numerical transcript.

Consequently the proposed `M_hat²`, radius and numerical UCB cannot be reconstructed from those scalar CSV columns alone. Missing norms must never be replaced by zero, by an exact Frobenius norm, or by an offline spectral calculation. The final estimates use a different fresh probe stream and do not recover the missing checking norms. This is a limitation of evaluating this specified formula, not a proof that every conceivable scalar-statistic bound is impossible.

The saved operator roster, seeds, generator implementation and prefix-QR implementation do permit numerical regeneration. To reproduce an old checking transcript, first regenerate the matrix/operator and the exact original `d×max(q)` sketch, rebuild the cached prefix actions, then regenerate each original `d×s` checking sign array using its original shape. Changing `s` in a row-major random-array draw and taking its first columns does not generally preserve the old smaller-shaped sign array. A larger nested checking stream would need its own declared generation contract.

Regeneration requires real oracle applications: attempted sketch columns plus actual basis rank to rebuild the cache, then one `Ag_i` call per checking vector. These belong in a separate physical replay ledger. They do not become free historical observations. The new development replay retained all 48 main matrices and 3,072 paths per alternative, but reserved checking/final costs without drawing their checking vectors; its risk tables therefore do not supply the missing norm transcript either.

For a retained checking product and cached `AQ0`, the needed vector is

\[
H_0g_i=R_0\{Ag_i-(AQ_0)(Q_0^Tg_i)\}.
\]

Both residual projections require basis arithmetic, not a second oracle product. A future run should save the individual paired forms and baseline product squared norms, with an explicit shared-probe identity and query ledger. Full vectors can also be saved for stronger auditability. Operator-generation parameters and exact risks remain outside the controller interface.

## Deterministic nonacceptance proof

Assume `A` is PSD, so `H0=R0 A R0` is PSD. Put

\[
B=\max_i\|H_0g_i\|^2,\quad
c=\frac{s}{s-1}\frac d4,\quad
K=\frac2\theta\sqrt{\frac{1-\delta_\Delta}{s\delta_\Delta}
 \left[\beta_s(\ell_a^{-2}+\ell_0^{-2})+\frac2{\ell_a\ell_0}\right]},
\quad\beta_s=14+\frac2{s-1}.
\]

For every realized coordinate-Rademacher probe, `||g_i||²=d`, and

\[
0\le X_{0,i}=g_i^TH_0g_i\le\sqrt d\,\|H_0g_i\|\le\sqrt{dB}.
\]

The variance of the empirical uniform distribution on numbers in an interval of length `sqrt(dB)` is at most `dB/4`. Correcting its divisor from `s` to `s−1` gives

\[
\widehat\sigma_{0,s}^2\le cB.
\]

Since the candidate sample variance is nonnegative,

\[
\widehat\Delta\ge-\frac{cB}{\ell_0}.
\]

The observable norm estimate is exactly `M_hat²=B/theta`. The two branches of the specified bound consequently satisfy

\[
\boxed{U\ge B\min\left\{\frac2{\theta\ell_a},\ K-\frac c{\ell_0}\right\}.}
\]

If the coefficient in braces is positive and `B>0`, then `U>0` for every checking outcome. If `B=0`, the baseline sample variance is zero, the hatted difference is nonnegative, and the first branch is zero; hence **`U=0` exactly**, even without assuming the candidate observations vanish. The strict acceptance rule therefore abstains in both cases. This is a pathwise formula obstruction, independent of the bound's coverage event or the unknown exact risks.

At `s=8,theta=.02,delta_Delta=.004,d=256`, `c=73.14285714`. Even dropping all candidate-count contributions gives

\[
K\ell_0\ge\frac2\theta\sqrt{\frac{1-\delta_\Delta}{s\delta_\Delta}\beta_s}
=2108.6556313>c.
\]

Thus this eight-check calibration cannot certify strict improvement for any positive final counts in dimension 256. This statement does not require an empirical assumption that `B` is nonzero.

## Actual count and calibration audit

`audit_transcript.py` joined all **49,152** development path/case rows to their policy-budget ledger rows. Each alternative contains all 48 matrices and 64 paths per matrix. The actual ranks are `r0=23` and `ra=qa` on every retained path. Thus the original final count is `ell0=50`, and `ell_a=96−2qa−s`. Every charged policy total is 96. Full rank was verified from saved actual counts rather than silently assumed.

Each calibration separately has total failure allowance at most 0.05:

| s | theta | delta_Delta | norm failure | total failure |
|---:|---:|---:|---:|---:|
| 8 | .02 | .004 | .0456446613 | .0496446613 |
| 12 | .125 | .02 | .0291351800 | .0491351800 |
| 16 | .2 | .025 | .0215105726 | .0465105726 |
| 24 | .3 | .025 | .0138439239 | .0388439239 |

The table below gives the positive coefficient `L` in `U >= B L` using those actual counts. It is an analytic nonacceptance result; **no historical numerical UCB or norm vector was regenerated**.

| qa | s=8 | s=12 | s=16 | s=24 |
|---:|---:|---:|---:|---:|
| 24 | 2.500000 | .444444 | .312500 | .178822 |
| 26 | 2.777778 | .500000 | .357143 | .333333 |
| 28 | 3.125000 | .571429 | .416667 | .416667 |
| 32 | 4.166667 | .800000 | .625000 | .833333 |

Complete coefficients and actual counts are in `DETERMINISTIC_ACCEPTANCE_GRID.csv`; reconstruction and source hashes are in `TRANSCRIPT_VALIDATION.json`. With a strict rule, every case would use its paid fallback. This does not turn the historical heuristic's decisions into confidence-certified decisions, and finite sampled-MSE harm fractions must remain distinct from conditional-risk harm.

## Filtration, coverage and method scope

The analytical pre-checking sigma-field `F` must freeze the matrix for conditional analysis, all range-sketch randomness and resulting bases/cached images, candidate proposal, actual ranks, budget counts, checking count, calibration and any action-selection choices made before the checks. It must leave the new checking vectors independent iid coordinate Rademacher. It cannot also reveal their realized signs while retaining that conditional-independence assertion. Conditioning on a fixed matrix for analysis does not authorize exposing its latent spectrum, norm or exact risks to the implemented controller.

`M_hat²` is computed from the new checks and is not `F`-measurable. The proof first uses Cantelli with the true fixed norm, intersects that event with the norm-certificate event, and then replaces the true norm by the observed upper certificate. It uses a union bound; it does not condition Cantelli on the realized norm estimate, and it does not assume the two events are independent.

The displayed failure allowances are **per fixed method**, not simultaneous coverage of all 16 alternatives. Choosing among checked candidates or stopping times requires an explicit joint argument. When several candidates share exactly the same baseline norm event, that norm failure may be paid once, but the remaining Cantelli failure allocations must still sum within the total allowance. At the eight-check calibration, four shared-norm candidates with `delta_Delta=.004` each would have union allowance `.04564466+4*.004=.06164466`, exceeding .05. No such multi-candidate confidence claim is made here.

The source's secondary scalar-range bound can algebraically be negative when the candidate range is sufficiently smaller than the baseline range: for positive baseline range its criterion is `range_a/range_0 < sqrt(ell_a/ell_0)/(2*N_off)`, with `N_off=d(d−1)/2`. Its failure allowance `(3/4)^(s−1)` is below .05 at `s>=12`, but not at `s=8`. This is a separately declared bound, not this shared-norm formula. Neither its transcript nor its acceptance was reconstructed; it was not implemented as the primary method or combined post hoc with this one. In any case, the failed complete-roster ideal-paid gate remains a cost lower bound for every binary selector between the same paid actions.

## Implementation and validation

`certificate.py` accepts only paired scalar forms, required per-probe baseline product squared norms, frozen final counts and calibration. It does not accept a matrix, spectrum, exact risk or supplied exact norm. It returns the sample variances, hatted difference, norm certificate, beta, radius, both branches, final bound and strict decision. Missing norms are an error. It validates the **actual** number of observations and rejects failure allowance above .05, including applying the paper's sixteen-check parameters `.2,.025` at only eight checks.

`test_certificate.py` passes independent all-pairs versus disjoint-statistic arithmetic checks, zero-norm tie abstention, missing/invalid transcript rejection, every declared calibration, and a separate nine-dimensional dense/cache identity test with nonproduction seeds. In the tiny test, eight queried common `Ag` products supply both actions' forms and baseline product norms; computing the certificate adds zero oracle calls. Independently counted dense-reference products are validation work. These checks validate the numerical implementation, not floating-point confidence coverage or a completed production estimator.

Reproduce the audit from the workspace root, using the existing virtual environment and one BLAS thread:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
q_finding/results_20261019_v1/.venv/bin/python results/observable_confidence_policy_20261021_v1/test_certificate.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
q_finding/results_20261019_v1/.venv/bin/python results/observable_confidence_policy_20261021_v1/audit_transcript.py
```

`rtk` is unavailable in this environment; the standard-command fallback follows the workspace instructions. The first command performs only the declared tiny validation; the second reads saved scalar/cost tables and makes no oracle calls. Neither command launches an independent production study.
