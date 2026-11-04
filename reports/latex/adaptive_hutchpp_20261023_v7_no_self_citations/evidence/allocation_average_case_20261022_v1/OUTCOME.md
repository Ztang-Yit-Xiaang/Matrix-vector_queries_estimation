# Average-case allocation: a structural result and its present evidence

Date: 2026-10-22. Target: average normalized MSE over a declared matrix distribution, not optimality for each matrix. This corrects the emphasis of the earlier universal-counterexample investigation.

## What was found

The saved data show a useful average structure that individual matrices generally lack: diminishing mean reductions in residual variance. Under that condition, two adjacent mean marginal comparisons locate a global average-risk minimum over every feasible integer sketch width. There is no requirement that individual matrices prefer the same width or have diminishing gains.

This does not make 24% the exact winner. On the historical 49-percentage grid, its recorded average is within **3.524% of every feasible alternative's recorded average** (the precise excess above the minimum is 3.5232436%). At budget160, its recorded average is only **0.2708%** above the minimum over all80 feasible integer widths. This is a defensible near-optimal-on-the-recorded-average result, not a proof about a new population.

## Target and accounting

Let A be drawn from a specified population, and let omega represent construction randomness. A is nonzero, so normalization by ||A||F² is defined. Write Hq=(I−Qq Qqᵀ)A(I−Qq Qqᵀ). For fresh coordinate-Rademacher final probes, define normalized single-probe variance

    v(A,omega,q)=2||offdiag(Hq)||F²/||A||F².

For a fixed budget m, acquired sketch count q and actual accepted rank rq, the normalized risk is

    Jm(q)=E[v(A,omega,q)/(m−q−rq)].

Every counted final denominator must be positive. This is the no-extra-check fixed-allocation comparison. Any checking/construction overhead beyond q+rq must be charged before using this formula. Fresh-final conditional unbiasedness is the matrix-level prerequisite behind the MSE identity; it is not newly proved by the scalar theorem below.

If rq=q almost surely throughout the declared grid, define

    Vbar(q)=E[v(A,omega,q)],  Lq=m−2q>0.

Then Jm(q)=Vbar(q)/Lq. Expectations here include normalization before averaging. If ranks are random, retain the expectation of the risk ratio. Observing full ranks in a finite saved cohort does not prove almost-sure full rank in its generator population.

## Average marginal theorem

Let q=0,...,N, with 2N<m. Suppose the MEAN variance drops

    d(q)=Vbar(q)−Vbar(q+1), q=0,...,N−1,

are nonincreasing in q. No corresponding condition is imposed on any individual matrix or sketch path. For an interior k, if

    d(k) <= 2 Vbar(k)/(m−2k) <= d(k−1),

then

    Jm(k) <= Jm(q) for EVERY q=0,...,N.

This is an all-width conclusion, not just a comparison against equal thirds. Endpoint minimizers have the corresponding one-sided condition. A mixture can satisfy the mean-shape assumption even when individual curves violate it.

Proof. Define B(q)=(m−2q)d(q)−2Vbar(q). Direct subtraction gives

    Jm(q+1)−Jm(q)=−B(q)/[(m−2q)(m−2q−2)],
    B(q+1)−B(q)=(m−2q−2)[d(q+1)−d(q)] <=0.

The local conditions are exactly B(k−1)>=0 and B(k)<=0: use Vbar(k−1)=Vbar(k)+d(k−1) to check the former. Thus Jm decreases weakly up to k and increases weakly afterward. This proves the global comparison. The theorem generalizes to arbitrary deterministic increasing cost schedules using energy removed per additional paid query, rather than two-query steps.

For m160 and rounded24%, k38 and Lk84. The test becomes

    d(38) <= Vbar(38)/42 <= d(37).

These are meaningful testable average-capture hypotheses, not properties proved for the project population. In the historical estimates, the condition instead holds at k35; it FAILS at k38. We do not assume away that failure to select24%.

## Exact reanalysis of saved outputs

Read the unchanged test rows in `q_finding/results_20261019_v1/main/risk_curves_by_q.csv`:186 held-out matrices and four budgets. Reconstructed each recorded mean curve with exact rational arithmetic on the saved decimal outputs. Verified all recorded rank_min/rank_max equal q and final counts equal m−2q for ALL widths used. No new random draw, matrix-vector query, bootstrap or estimator run occurred.

| Budget | Widths compared | Recorded average-minimizing q | q/m | Rounded24% q |24% excess over integer minimum | Matrices violating individual diminishing gains |
|---:|---:|---:|---:|---:|---:|---:|
|60|0–29|8|13.33%|14|8.5811%|176/186|
|96|0–47|18|18.75%|23|2.1153%|181/186|
|160|0–79|35|21.875%|38|0.2708%|185/186|
|256|0–127|70|27.34375%|61|4.8757%|186/186|

All four recorded MEAN variance curves have zero violations of diminishing gains. All four adjacent tests hold at the recorded minimizing q. The recorded condition fails at the rounded24% width in each budget. The individual-violation counts are descriptive checks of saved finite-path curves; violations can reflect construction randomness as well as matrix structure. They do not estimate the proportion of matrices whose exact construction-expected curves violate shape.

Across budgets, a single fixed percentage is a different optimization problem from choosing a separate q per budget. Using the existing49-policy aggregate of744 matrix-budget cases, the lowest recorded mean is17%, and

    recorded J(.24)/min_{a in {1%,...,49%}} recorded J(a)
       =1.0352324361261984.

In particular, exact rational comparison of the saved aggregate decimals proves recorded J(.24)<=1.03524 recorded J(a) for EACH of those49 choices. Percentages11% through24% are all within5% of the recorded grid minimum. This is a broad good region, not evidence for an exact universal constant24. The49-policy source is a ratio-of-aggregate-normalized-means comparison, not average casewise risk ratios. The curve minima were examined after outcomes and are not independently validated selectors.

The requested1%–99% sketch-width grid has only1%–49% feasible in this recorded full-rank study: q+r<m and r=q. Fractions above that need a different rank/cost law or fallback policy and were not evaluated here. No values are imputed for them. The all-integer comparisons above are broader than the feasible integer-percentage subset at each budget.

The separate fresh96-matrix study only evaluated17%,24%,thirds. Both smaller allocations outperform thirds on that mixture's observed averages; its primary17%-24% interval is inconclusive. It does not supply an all49-choice validation or prove that these historical shapes hold in the fresh target population.

## How to turn the empirical result into a population guarantee

Here is a second proved theorem that does not require any shape or deterministic-rank assumption. Let R(a) be the correctly formed population risk of each declared feasible policy and Rhat(a) an observed/reference curve. Suppose a simultaneous event gives

    |R(a)−Rhat(a)| <= eps for EVERY a in S.

If Rhat(k)<=Rhat(a)+eta for EVERY a in S, then on that event

    R(k)<=R(a)+eta+2eps for EVERY a in S.

Proof: R(k)<=Rhat(k)+eps<=Rhat(a)+eta+eps<=R(a)+eta+2eps. Thus a genuine95% simultaneous uniform error guarantee would give a95% all-choice population regret guarantee. Individual95% intervals do not supply that simultaneous event. Neither old finite-path averages nor the fresh three-policy bootstrap supplies such an event for all49 policies. No numerical population regret bound is claimed here.

A multiplicative version is also checked: if 0<=eps<1, C>=0,

    (1−eps) F(a)<=R(a)<=(1+eps)F(a), all a in S,
    F(k)<=C F(a), all a in S,

then (1−eps)R(k)<=C(1+eps)R(a) for every a. Equivalently its comparison factor is C(1+eps)/(1−eps). This tolerates distribution shift or curve approximation ONLY if that uniform envelope is separately established. It supplies no unproved error bars.

## Mathematical verdict and formal boundary

**CONDITIONALLY VALID / LEAN-CHECKED for the finite weighted-population structural and transfer theorems**, subject to the checker receipt in `LEAN_CHECK.json`. The formal mean-risk identity averages scalar conditional risks over an arbitrary finite probability weighting; no individual-curve shape is assumed. The minimum theorem uses only the weighted mean shape, deterministic costs and positive remaining budgets. The transfer theorems concern arbitrary scalar risk functions and therefore can be applied to an already correctly formed rank-aware risk.

The two-query margin specializations are separately checked. An arbitrary measurable/infinite matrix-generator expectation, the fresh-final matrix-to-scalar bridge, actual randomized range construction and a distributional proof of mean shape are not new formalizations. The numerical CSV calculation is reproducible exact arithmetic on recorded decimals, not Lean verification of actual matrix risks. It has no statistical confidence guarantee.

The substantive new evidence is that average regularity appears in all four historical curves despite almost universal individual irregularity. The strongest present conclusion is that24% is near the best tested average region; exact superiority over every other percentage on the target population remains unproved and is not supported as an observed minimum by the broad historical sweep.

No report or slide was modified. No novelty claim or external result is needed for these elementary finite-mean and marginal calculations.
