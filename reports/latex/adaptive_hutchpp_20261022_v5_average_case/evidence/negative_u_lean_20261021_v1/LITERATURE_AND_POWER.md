# Literature applicability, positive-residual power, and paid cost

Task dated October 21, 2026; module verification completed October 22, 2026. This companion contains mathematical derivations and a primary-source audit; it reports no new stochastic experiment or oracle product. It makes no novelty claim. Lean status is recorded per result below and in the final result register; prose alone is not a machine check.

## 1. Comparator and permitted endpoint inputs

Conditional on frozen pre-checking information, all checking signs are fresh and independent across the 16 checks, shared across the baseline and candidate. Original count `ell0=158`; construction plus checking leaves `ell_paid=ell_a=140` for **both** selected actions. Thus `Delta=sigma_a²/140−sigma_0²/158`. Rejection incurs all costs.

At `theta=1/5`, `delta_L=1/40`, `U_sep=2 Mhat_a²/140−S0²/(40*158)`. When `S0²>0`, its observable strict-negativity condition is exactly

`Mhat_a²/S0² < (1/40)*140/(2*158) = 7/632 = 0.0110759493670886…`.

This is a transcript criterion, not a population power theorem. Runtime inputs are products `Ag_i`, charged cached `AQ_a`, bases and the frozen tuning/count choices. Product reconstruction `H_a g_i=R_a[Ag_i−(AQ_a)(Q_a^T g_i)]` uses no additional operator product only when those full cached products exist. Scalar summaries alone are insufficient. All of their acquisition costs remain in the ledger. The structural parameter below occurs in a power-class assumption, not as a hidden runtime norm input.

## 2. A useful nonzero-variance class

The following is an explicit, intentionally strong geometry class, separate from the old development cohort. Let

`u=(e1+e2)/sqrt(2)`, `v=(e3+e4)/sqrt(2)`, `w=e5`,

`A=uu^T+t vv^T+ww^T`, `Q0=w`, `Qa=[w,u]`, `0<t<=1/100`.

These are exact orthonormal nested bases. The residuals are `H0=uu^T+t vv^T`, `Ha=t vv^T`. For one checking sign vector put `B=1{g1=g2}`, `C=1{g3=g4}`. Disjoint coordinates make B and C independent fair bits, and different checking vectors give independent copies. Direct matrix algebra gives

`X0=2B+2tC`, `Xa=2tC`, `sigma0²=1+t²`, `sigmaa²=t²>0`,

`||Ha g||²=2t²C`, hence `Mhat_a²<=10t²`.

In particular `Delta=t²/140−(1+t²)/158<0` throughout the declared interval. Exact matrices, orthonormality, residual identities, scalar formulas, both population variances, the candidate product formula and deterministic scalar margin are targeted in `lean/RandNLA/NegativeUPower.lean`; consult the checker register for completed scope.

This is a strong-removal class: `sigma_a²/sigma0²=t²/(1+t²)<=1/10001`. It proves usefulness beyond zero residual, while retaining the conservatism limitation; it does not show reliable detection of modest variance reductions.

### Acceptance derivation

Let k of the sixteen B bits equal one. The elementary identity

`S0² = [1/(16*15)] sum_(i<j) (X0_i−X0_j)²`

implies that if `1<=k<=15`, each of the `k(16−k)` cross-B pairs has absolute difference at least `2(1−t)`. Consequently

`S0² >= 4 k(16−k)(1−t)²/(16*15) >= (1−t)²/4`,

`U_sep <= t²/7−(1−t)²/25280 < 0`.

The last strict inequality holds under the larger explicit condition `25280t²<7(1−t)²`, equivalently, for `0<t<1`,

`t < sqrt(7)/(sqrt(25280)+sqrt(7)) = 0.0163679079810…`.

The simple rational class `0<t<=1/100` leaves a strict margin. No successful detection of all small negative Deltas is asserted.

Indeed this family's true `Delta<0` requires only `9t²<70`, much less restrictive than the sufficient acceptance condition. The power result identifies one explicit region where the certificate works; it leaves a large beneficial region without a useful power guarantee.

For the converse, if every B bit agrees, `S0²=t² S_(2C)² <= (16/15)t²`. If some C=1, `Mhat_a²=10t²` and

`U_sep >= t²/7−t²/5925 >0`.

If every C=0, both terms vanish and `U_sep=0`. Therefore, throughout `0<t<=1/100`, acceptance is **exactly** the event that both B values appear. Its probability is

`p=1−2*(1/2)^16=1−2^-15=32767/32768`.

The exact-equality statement remains **INFORMAL**. The weaker useful power statement `P(U_sep<0)>=1−2^-15` is now composed from actual matrix transcripts and the iid sign law in compiled `RandNLA.NegativeUPower.acceptance_probability_lower`; it does not assume acceptance as a premise. The aggregate checker/axiom audit is recorded separately. A deterministic sufficient-condition theorem and a separate fair-bit event-law theorem would not by themselves establish this composition.

### Complete paid-policy mean MSE

With an independent final batch, conditional on the checking transcript the selected estimator is unbiased and has MSE `t²/140` on acceptance and `(1+t²)/140` on rejection. Averaging gives

`MSE_policy = [(1−p)(1+t²)+p t²]/140 = (t²+2^-15)/140`.

Against the original unchecked baseline `(1+t²)/158`, the exact ratio is

`rho(t)=(79/70)*(t²+2^-15)/(1+t²)`.

It is increasing in t², and for `0<t<=1/100` it is at most

`rho(1/100)=211167/1433743360=0.000147283681230091…<1`.

At t=0 this recovers the separate perfect-removal ratio `79/2293760`. The exact d5 formula above remains **INFORMAL**, but the displayed uniform ratio upper bound and MSE upper bound `(t²+2^-15)/140` are now proved for the actual selected estimator under the checking/fresh-final product law in compiled `complete_selected_policy_mse_ratio_le` and `complete_selected_policy_mse_le`; `complete_selected_policy_mean` proves unbiasedness. This is checking- and final-probe-averaged **mean squared error**, not realized error, posterior safety conditional on acceptance, or a guarantee for the old data cohort. Scalar mixture algebra alone would be an explicitly partial formal result.

### Nonzero diagonal residual is different

A diagonal `Ha!=0` has constant Rademacher scalar observation, hence `sigma_a²=0`, while `||Ha g||²=||Ha||_F²>0` for every sign vector. Its positive norm term can prevent acceptance. The two-block class above genuinely retains `sigma_a²=t²>0`; it does not exploit that diagonal exception. In high dimensions a small retained Frobenius energy is an extra geometry assumption, not a consequence of small retained scalar variance.

## 3. Direct paired contrast and dependence

For frozen positive counts define `h(z_i,z_j)=(Xa_i−Xa_j)²/(2 ell_a)−(X0_i−X0_j)²/(2 ell0)`. Independent copies satisfy `E[(X−X')²/2]=Var(X)`, so `Eh=Delta`. Since

`sum_(i<j)(x_i−x_j)²=s*sum_i(x_i−xbar)²`,

the all-pairs average satisfies exactly

`[1/choose(s,2)] sum_(i<j)h(z_i,z_j)=S_a²/ell_a−S0²/ell0`.

Sixteen iid **base observations** give 120 dependent pair terms; only eight disjoint pairs can be independently treated as scalar contrast observations. The kernel is degree four in the signs after squaring quadratic-form differences. The degree-two kurtosis constant 15 is not a valid imported fourth-moment bound for this kernel without another proof.

If the population scalar ranges have pre-checking certified widths `Ra,R0`, then the kernel lies in

`[L,U]=[−R0²/(2ell0), Ra²/(2ell_a)]`, with width `B=U−L`.

For `B>0`, normalize by `(h−L)/B`. Observed sample extrema do not certify population bounds. A same-batch random bound cannot be treated as a fixed range by conditioning on its favorable event; simultaneous control, an independent range batch, or another valid union argument must establish the required theorem. Finite support establishes existence of a bound, not free access to a sharp bound.

## 4. Primary literature to lemma mapping

The following is a selective applicability check, not a prior-art/novelty certification. Constants below are direct deterministic evaluations of the displayed formulas at delta=.05.

### Maurer–Pontil (2009), Theorems 4 and 11

[Original COLT PDF](https://www.cs.mcgill.ca/~colt2009/papers/012.pdf), PDF pp.2 and4. For independent observations in [0,1], Theorem11 (iid Theorem4) bounds expectation minus average by `sqrt(2 V_n log(2/delta)/n)+7 log(2/delta)/(3(n−1))`, using ordinary unbiased sample variance. With eight independent disjoint contrasts, normalized to [0,1], the additive term is `7 log40/21=1.22962648470`; the square-root coefficient is `0.96032279132`. Using n=120 is invalid. For sixteen independent scalar observations the additive term is `0.57382569286`, but those observations are not independent pair kernels. A prechosen/certified population range is required. No such range is supplied by observed extrema. Status: theorem applicability mapped, **NOT FORMALIZED** here.

### Peel–Anthoine–Ralaivola (2010), Theorem 3

[Original NeurIPS PDF](https://papers.neurips.cc/paper/4081-empirical-bernstein-inequalities-for-u-statistics.pdf), PDF pp.3–5, equations10–13. The symmetric bounded kernel has order m, iid base count n, and effective count n/m (paper assumes divisibility). For n16,m2, equation12 has additive term `5 log80/8=2.73876664667`; equation13's `b2=385/6` makes its additive term `45.19298558525`. Its empirical scale is an order-four U-statistic requiring symmetrization, not the sample variance of 120 independent pair values. Normalization caution: printed equation10 uses a squared difference without 1/2, but its following expectation claim identifies it with kernel variance; independent-copy algebra gives twice variance. Reconcile this normalization before importing that equality; this note does not claim the concentration conclusion is invalid. The additive-only obstruction holds regardless. Status: conservative printed constants evaluated; **NOT FORMALIZED/imported**.

### Nguyen (2019), Theorem 1, inequalities20–21

[Original arXiv PDF](https://arxiv.org/pdf/1903.01679), PDF pp.9–12. For iid base observations, a symmetric [0,1] order-m kernel uses `f=floor(n/m)`, `g=floor(n/(2m))` and empirical kernel-variance estimate W. Raw `eta=(h12−h34)²/2` need not be symmetric; use its full permutation symmetrization and corresponding `Wtilde`. At n16,m2, f8,g4 and `L=log40`, both bounds start `sqrt(2 Wtilde L/f)`. Their additive terms are respectively `f^(-1/2)*(2g)^(-1/4)*L^(3/4)+4L/(3f)=1.17438186962` and `(sqrt2/2+sqrt42/6)*sqrt(2/(fg))*L+4L/(3f)=2.26303246201`. They are one-sided bounds; simultaneous two-sided use needs its stated allocation. Status: all-pairs dependence mapped, constants evaluated, **NOT FORMALIZED**.

### Rudelson–Vershynin (2013), Theorem 1.1

[Original arXiv PDF](https://arxiv.org/pdf/1306.2872), PDF p.2. Independent mean-zero sub-Gaussian coordinates with psi2 norm at most K satisfy a quadratic-form tail bounded by `2 exp[−c min(t²/(K⁴||A||_F²),t/(K²||A||))]`. Coordinate signs meet the distributional hypothesis. This can address a single matrix quadratic form or `||Hg||²=g^T H^T H g`; it does not directly address the degree-four paired-variance kernel. The unspecified positive universal c does not yield a deployable finite numeric threshold. Any retained geometry norms and reduction would also need observability and cost analysis. Status: a research direction, **NOT FORMALIZED/imported** and no numeric confidence endpoint obtained.

### Small-sample verdict for these direct imports

For the normalized direct contrast with range [L,U] containing zero, its sample mean is at least L. Each additive coefficient above is greater than one (even before its nonnegative empirical-scale term). Therefore the resulting unmodified endpoint obeys `UCB >= L+B = U>=0` at n16/delta.05. This refutes usefulness of **these particular direct formula substitutions** at the stated count; it is not an impossibility theorem for all paired or geometry-sensitive endpoints. Reducing confidence allocation makes those floors larger. No expensive new formalization of these ineffective constants was attempted.

## 5. Paid-cost gate from preserved complete-cohort evidence

Read-only sources: `results/checking_repairability_20261021_v1/REPORT.md`, `BREAK_EVEN.csv`, `AUDIT.json`; 48 matrices, 3072 saved paths, fixed m96, four frozen candidate widths. They are development evidence. The ideal paid mean-risk ratio for candidate q is `50 mean(min(v0,va))/mean(v0)/(96−2q−s)`, with every action fixed. Exact variances occur only in this offline diagnostic.

| q | Largest integer new-check count with strict ideal aggregate gain | Ideal ratio at s8 |
|---:|---:|---:|
|24|1|1.16501773789|
|26|2|1.14016484101|
|28|4|1.11657269293|
|32|4|1.15184215271|

The current Paley–Zygmund proof allowance has infimum `(2/3)^s`; at s7 it is `0.0585276634659>0.05` before the baseline allowance. At least eight fresh checks are required merely to make a 95% allowance feasible under this argument. This bounds the proof allowance, **not** the actual failure probability. Hence its feasible checking counts do not overlap the saved cohort's strict ideal headroom for these actions. A sharper endpoint at sixteen new checks cannot remove this obstruction. Product reuse with a new valid dependence argument, changed declared actions/population, or explicit affordable structural information are separate research targets; none has been demonstrated on that cohort here.

The favorable d5 structural class proves a mathematically affordable situation at m160 under its specified basis construction ledger. It neither overturns the cohort's paid gate nor supplies a held-out empirically validated allocation policy. No old report/deck/experimental output was edited, and no new stochastic/checking/final outcome or matrix-vector experiment was generated for this note.

Its paid-policy statement is conditional on the declared frozen construction history. One compatible four-product construction outcome is: an initial sign sketch misses both u and v, leaving w; cache A w; a second sketch hits u and misses v, yielding u after projection; cache A u. These outcomes have positive probability, but neither a Lean construction-history distribution nor the cost of retrying unsuccessful sketches is asserted here. The endpoint/policy theorem averages the actual subsequent checking and fresh final probes with every stipulated construction product charged.

## 6. Remaining boundaries

The actual d5 event bridge (lower acceptance bound) and fresh-final selected-estimator process (upper MSE/ratio bounds) now compile as public declarations; their complete axiom/skill-checker record belongs to the aggregate validation. Exact d5 acceptance/MSE equalities, general random-history measurability/conditional lifting and repeated/adaptive testing remain separate. Runtime QR, finite-precision matrix products and conservative outward rounding are not verified by exact-real Lean arithmetic. No theorem here claims posterior correctness conditioned on acceptance, and no minimum of separately calibrated endpoints is authorized without combined error control.
