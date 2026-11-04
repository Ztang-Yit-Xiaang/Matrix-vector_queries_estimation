# Observable inputs and paid query ledger

## Frozen model and runtime inputs

Before checking, freeze the finite symmetric matrix A as an oracle, orthonormal bases Q0,Qa, total budget m, original baseline charge c0, committed union-of-construction charge c_pre, checking count s, and tuning parameters theta,delta_L. In the project interface the candidate basis is nested. The mathematical coverage argument itself needs only a symmetric candidate residual and the actual baseline scalar observation; it does not use nesting or PSD.

For each fresh coordinate-sign vector g_i, acquire and retain the **full** product Ag_i. Already paid cached products AQ0,AQa and the bases allow

    R_b = I-Q_b Q_b^T
    H_b g_i = R_b [Ag_i-(AQ_b)(Q_b^T g_i)]
    X_bi = g_i^T H_b g_i.

The endpoint reads candidate product norms ||Ha g_i||² and baseline quadratic observations X0i, then forms their maximum and the ordinary unbiased baseline sample variance. It never reads true Frobenius norms, true variances, Delta, spectral gaps, or the small residual parameter used to specify a power class. Prechosen parameters may not be tuned after observing this batch without further error control.

The real-arithmetic product identity is an algebraic statement. Attribution of oracle calls and cached products to a running program remains a semantic/execution obligation. Scalar-only historical logs need not retain enough information to evaluate this endpoint; unavailable Ag or AQ cannot be reconstructed without charging their acquisition.

## Counted costs

| Item | Charge | Information retained |
|---|---:|---|
| Original baseline construction | c0 | Basis Q0 and required AQ0, plus any construction products needed by the declared procedure |
| Committed baseline/candidate construction union | c_pre | Q0,Qa, required AQ0,AQa and all already paid products; count each distinct paid oracle call once |
| Checking | s | One new Ag_i for each fresh check, shared by both actions |
| New norm-information calls | 0 **if** the above full products and cached AQ are available | Candidate norm uses the same checking products; vector arithmetic/storage still cost time |
| Selected candidate final probes | m-c_pre-s | Fresh independent products, not reused checks |
| Rejected candidate / paid fallback final probes | m-c_pre-s | Return to Q0; construction/checking charges stay spent |
| Counterfactual unchecked original baseline | m-c0 | Distinct comparator with no candidate/checking bill |

All final counts must be strictly positive. A declaration that construction costs c_pre is not a proof that a particular QR/range-finder implementation paid exactly that count. Finite exact-real Lean mathematics does not certify floating-point multiplication, cancellation, QR, rank decisions or rounding.

## Exact example and positive-residual class

Both declared examples use m=160,c0=2,c_pre=4,s=16. Thus ell0=158, ell_paid=140; the paid fallback has the same 140 final probes as the candidate. These are the specified frozen-ledger examples. No new numerical products are acquired to instantiate the mathematical examples.

There are two construction/sketch calls plus their corresponding cached basis products in the declared full-rank two-column construction accounting. Any different construction or acquisition architecture must supply its own actual union ledger. Conditioning on the declared bases is legitimate frozen-model analysis; the result does not prove that a particular range finder always produces those bases or meets the declared costs.

## Saved development-cohort affordability gate

Read-only sources: `results/checking_repairability_20261021_v1/REPORT.md`, `BREAK_EVEN.csv`, and their existing audit. The cohort has 48 matrices and 3072 paths per fixed candidate. Holding those saved actions fixed, the maximum integer checking counts with strict **ideal aggregate** headroom are q24:1, q26:2, q28:4, q32:4.

For the present norm argument, theta in (0,1) implies the norm-failure allowance is strictly larger than (2/3)^s. At s≤7 its infimum alone exceeds 0.05, even before reserving a positive baseline Markov allowance. At least eight checks are necessary for this proof to establish 95% coverage for some tuning; this is a statement about the bound's allowance, not a lower bound on actual noncoverage.

The two count ranges have no overlap on those four saved actions. Better decision statistics with 16 **new** checks cannot remove that particular paid-cost obstruction. Valid use of already paid information would need a dependence/conditioning proof; a changed action set or structural target class would need its own declared comparison. These data remain development evidence, and no policy is tuned or validated on them in this task. No stochastic experiment, bootstrap, matrix-vector experiment or new oracle query is run.
