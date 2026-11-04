# Independent audit of the observable confidence bounds

Date: 2026-10-21. Auditor: independent `paid_math` agent, using the `mathproof-debug` audit workflow. Read the current `AGENTS.md` and `UROP_TRACKER.md`, the complete `deliverables/Delta_Upper_Bound_20261021/main.tex`, its `PROOF_STATUS.json`, `AUDIT.txt` and `CHECKS.json`, and the new development-screen contract. No old source, experiment or tracker was edited.

**Verdict:** the supplied all-pairs variance bound, observable same-batch norm certificate, union-event substitution and scalar-range alternative are valid informal derivations under their stated frozen-action assumptions. This audit does not establish a floating-point confidence guarantee, Lean verification, useful acceptance or whole-policy repayment. The main source's recorded SHA256 is `4b11f2955272b9892089e0435b00b28d75df8edd58510b737c3f3929317d3631`.

## Objects, conditioning and comparison target

Condition on pre-checking information freezing a real symmetric matrix, nested orthonormal-column bases `Q0`, `Qa`, positive final counts `ell0`, `ella`, checking count `s>=2`, and all confidence parameters. Fresh coordinate-Rademacher vectors are independent across checks and of this information; the two actions share each vector. Write `Rx=I-Qx Qx^T`, `Hx=Rx A Rx`, `Xx_i=g_i^T Hx g_i`, and `vx=Var(Xx_i)=2||off(Hx)||F^2`. The target is the signed final-risk difference `Delta=va/ella-v0/ell0`.

For comparison with the unchecked original estimator, use `ella=m-ca-s-b` and `ell0=m-c0`, where `cx=qx+rx` charges attempted sketch width and actual accepted rank and `b` is any separately acquired information cost. For two already-paid choices, both final counts equal the paid count. These are different contrasts. Every saved row and method label must identify the comparator explicitly.

The same-batch norm certificate below has `b=0` additional matrix-vector calls because the required oracle products are already among the `s` paid checks. It does not make those `s` queries free. A supplied norm envelope is a different method: it must be a valid declared prior or acquired with its own charged queries. Exact synthetic rank, spectrum or evaluator norm cannot silently enter that method's controller.

## All-pairs statistic and variance envelope

Use ordinary unbiased sample variances with divisor `s-1`:

`Delta_hat = var(Xa, ddof=1)/ella - var(X0, ddof=1)/ell0`.

This is the all-pairs statistic; it is not the report's disjoint-pair average. Its identity as an average of all squared pair differences does not make the dependent pairs independent observations. The source correctly uses the exact sample-variance/mixed-covariance identities rather than that false independence argument.

With `beta_s=14+2/(s-1)`, the source establishes

`Var(Delta_hat) <= [ beta_s*(va^2/ella^2+v0^2/ell0^2) + 2*va*v0/(ella*ell0) ]/s`.

The degree-two fourth-moment envelope 15 controls each marginal sample variance. The covariance identity gives the lower bound `Cov(vhat_a,vhat_0)>=-va*v0/s`; no nonnegative-covariance assumption is used. Zero-variance cases satisfy the same statements directly. No degree-four contrast is assigned kurtosis 15.

For a valid fixed pre-checking `M0>=||H0||F`, nesting gives `Ha=Ra H0 Ra` and `vx<=2 M0^2`. Cantelli therefore gives radius

`r(M0^2)=2*M0^2*sqrt((1-deltaD)/(s*deltaD) * [beta_s*(ella^-2+ell0^-2)+2/(ella*ell0)])`.

This radius belongs with `Delta_hat`, not with disjoint-pair observations. It works for every integer `s>=2`, including odd counts.

## Observable norm certificate and the same-data event

Freeze `0<theta<1` before checking. Let

`B=max_i ||H0 g_i||^2`, `Mhat_squared=B/theta`, and `eps_norm=[1-(1-theta)^2/3]^s`.

For one nonnegative observation `Z=||H0 g||^2`, `E Z=||H0||F^2` and `E Z^2<=3||H0||F^4`. The elementary second-moment small-ball inequality gives `P(Z>=theta E Z)>=(1-theta)^2/3`. Independent checks then imply `P(||H0||F^2<=Mhat_squared)>=1-eps_norm`. The zero-norm case is deterministic.

Apply the Cantelli bound first with the fixed true norm, not with the observed certificate as conditioning information. Intersect that event with the norm-certificate event and use monotonicity of the radius. Their dependence is harmless for a union bound. Thus

`U_norm=min(2*Mhat_squared/ella, Delta_hat+r(Mhat_squared))`

satisfies `P(Delta<=U_norm)>=1-deltaD-eps_norm`. Both branches are valid on the same intersection, so taking their minimum requires no additional failure allocation. Conditioning on the random observed `Mhat_squared` and reusing the fixed-prior proof would be unsupported; the source correctly avoids that step.

No norm-estimation query is added beyond the shared checks. With cached `AQ0`, for a checking matrix `G`, compute

`C0=Q0^T G`, `AR0G=AG-(AQ0) C0`, `H0G=AR0G-Q0*(Q0^T AR0G)`.

Then `B=max(columnwise_sum(H0G^2))`. The left residual projection is part of the stated vector identity. Scalar checking forms can equivalently use `sum((G-Q0 C0)*AR0G, axis=0)`. One `MatVecOracle(G)` supplies the common `AG` for both actions and the norm certificate; no dense projector or residual matrix is needed.

## Confidence calibration at the actual checking count

The requirement for 95% pointwise coverage is `deltaD+eps_norm<=.05`, not merely `deltaD<=.05`. Fixed choices recommended before independent outcomes are:

| s | theta | deltaD | eps_norm | total failure upper bound |
|---:|---:|---:|---:|---:|
| 8 | .02 | .004 | .0456446612793 | .0496446612793 |
| 12 | .125 | .02 | .0291351799725 | .0491351799725 |
| 16 | .2 | .025 | .0215105726385 | .0465105726385 |
| 24 | .3 | .025 | .0138439238668 | .0388439238668 |

These are deterministic pre-outcome calibrations, not fit to checking results. The source's sixteen-check choice cannot simply be reused at smaller `s`. At eight checks, even the infimum of the proved norm-failure allowance over positive `theta` is `(2/3)^8=.0390184423`, so allocating `.025` to the Delta tail cannot establish 95% by this argument. This proof cannot provide a positive Delta-tail allocation at `s<=7`, since `(2/3)^7>.05`. These are limits of the proved upper-bound allowance, not lower bounds on actual failure probability. Supplemental `s2`/`s4` replay results must therefore remain explicitly uncalibrated under this proof.

The `2/theta*sqrt((1-deltaD)/(s*deltaD))` radius multipliers before the count/beta factor are about 557.90, 32.33, 15.61 and 8.50 for these four rows. The eight-check construction is valid but especially conservative. Parameter choices, candidate and checking count must remain frozen in a tested policy; selecting the best of several observed bounds or stopping early requires simultaneous/sequential coverage and corresponding costs.

## A deterministic nonacceptance diagnostic

The following is an additional elementary diagnostic derived for this audit, not a claim already supplied by the source and not a general impossibility theorem for confidence methods.

Assume `H0` is PSD, as it is for PSD test matrices. Since `||g_i||^2=d`, Cauchy--Schwarz gives `0<=X0_i<=sqrt(d*B)`. The sample variance of numbers in an interval of length `sqrt(d*B)` is at most

`vhat0 <= s*d*B/[4*(s-1)]`.

Put `r=ell0/ella` and

`K=sqrt((1-deltaD)/(s*deltaD)*[beta_s*(r^2+1)+2*r])`.

Since the candidate sample variance is nonnegative, the second branch obeys

`Delta_hat+r(Mhat_squared) >= (B/ell0)*[2*K/theta - s*d/(4*(s-1))]`.

The first branch is also nonnegative. Consequently, if

`2*K/theta >= s*d/[4*(s-1)]`,

the complete norm UCB is nonnegative for every such transcript. Strictly negative acceptance is impossible in exact arithmetic. With a strict inequality and `B>0`, even nonpositive acceptance is impossible. At `B=0`, the cap branch equals zero; a rule accepting `U<=0` can accept this degenerate transcript, whereas a strict-negative rule falls back. Both rules retain the stated joint-event confidence property, but their behavior must be frozen explicitly.

Use actual positive final counts when evaluating this diagnostic. Full-rank costs at `d256/m96/q0=23` give `ell0=50`. For the lowest-cost candidate `qa24`, the above left coefficients are about 3,489 (s8), 215 (s12), 112 (s16), and 75.7 (s24), all exceeding the corresponding right coefficients 73.14, 69.82, 68.27, and 66.78. Larger candidate widths decrease the paid final count and increase the left coefficient. Thus all full-rank alternatives in the declared d256 development grid satisfy this nonacceptance condition with the calibrated parameters above, including q32. This is a structural looseness result for this particular formula and grid, not a reason to remove cases. Rank-deficient paths require their own actual-count calculation; full rank must not be silently assumed.

For a general symmetric residual, remove the factor four improvement: `vhat0<=s*d*B/(s-1)` still supplies a valid but weaker sufficient nonacceptance condition. The PSD argument is used here only as an explicit property of the experimental class, not as hidden information passed to the selector.

## Separate scalar-range alternative

For `d>=2`, let `Noff=d*(d-1)/2` and let `range_x=max(Xx)-min(Xx)`. The source's separately proved bound is

`U_range=Noff*range_a^2/ella-range_0^2/(4*Noff*ell0)`

with failure at most `(.75)^(s-1)`. The proof is valid: a largest quadratic-sign coefficient yields a one-quarter conditional chance of escaping any fixed center; condition on the first observation and use the remaining independent checks. The baseline lower bound is deterministic, so no second error allowance is omitted.

At `s8`, this proof provides a coverage lower bound of about86.65%, insufficient to establish95%; actual coverage could be higher. At `s12`, `s16`, and `s24`, the failure upper bounds are .0422351360, .0133634610, and .0013378550, so the latter counts establish at least95% coverage for this separate policy. It uses only already-paid scalar observations, with no norm prior or extra oracle queries. Its dimension factor can be severe, but nearly zero candidate range can permit acceptance where the norm bound is structurally nonnegative.

Norm and range policies can be evaluated separately with their own advertised coverage. Taking their minimum as one selector needs a joint failure allocation; their separate95% guarantees do not automatically give a95% guarantee for that combined minimum. Reporting several separately frozen policies also does not imply simultaneous95% coverage of all their conclusions.

## Complete policy and interpretation

Fresh final probes remain necessary after any decision. If paid actions use common final count `L` and the candidate is selected with probability `p`, complete-policy risk is `((1-p)*v0+p*va)/L`. It improves on the unstarted original estimator exactly when `p*(v0-va)>v0*(1-L/L0)`, where `L0=m-c0`. An ideal paid diagnostic has risk `min(v0,va)/L`, which must be screened before asking a confidence method to recover unavailable headroom.

Coverage for the original-comparator Delta controls `accept and candidate worse than original` jointly. Coverage for the paid-comparator Delta instead controls `accept and candidate worse than paid fallback`. Neither statement protects every fallback relative to the unchecked estimator, gives the same error rate conditional on acceptance, or establishes expected-MSE repayment. The certificate can be statistically valid and have poor complete-policy performance because it seldom accepts. A successful scalar or norm policy on a finite roster also does not become a universal allocation guarantee.

Historical scalar summaries do not supply the residual vectors required by the norm certificate, so they cannot be retroactively certified without reconstructing and charging the needed products. Development replays of previously inspected matrices are development evidence. Any subsequent claim of independent policy performance requires the matrix roster, proposal, confidence parameters, seeds, replication count, costs and metrics to be frozen before independent test outcomes, with all frozen cases retained.

## Scope of the two counterexamples

The source's `A=tI2` nested-projector example correctly has baseline Rademacher variance zero and candidate variance `t^2`, so nesting alone neither orders the Rademacher risks nor provides a finite dimension/count-only scale bound. This does not obstruct bounds using observable oracle scale.

The three-dimensional contrast-only family is also algebraically consistent. Its eigenvalues are nonnegative when `ell0/ella<=9/2`; compression leaves `Ha=2t*uplus*uplus^T+t*z*z^T`. The two centered normalized observations have variances `2*Delta_t` and `Delta_t`, and each disjoint contrast is zero with probability7/8 or `8*Delta_t` with probability1/8. Hence the all-zero contrast probability at32 checks is `(7/8)^16=.1180670870`, exceeding.05 while the true positive difference can be scaled without bound. The finite-sign-array argument rules out the specified everywhere-finite deterministic95% bound on that restricted information set. It does not rule out the full checking transcript, does not prove prescribed range-finder reachability, and does not contradict either observable bound audited above.

## Completed development-gate and report audit

The independent read-only reconstruction in `validate_development.py` passes; see `VALIDATION_DEVELOPMENT_INDEPENDENT.json`. It rebuilds all 49,152 four-risk rows from 15,360 saved replayed action states, verifies all 16 equal-matrix alternatives with every one of the 48 matrices and 3,072 paths, checks actual ranks/final counts and both kinds of ledger, and reproduces the old q23/q32 variances exactly. It executes no oracle queries. Physical prefix replay used 196,608 queries; the diagnostic executed zero checks and zero final probes. Every calibrated alternative has mean ideal paid risk above the original unchecked mean; the best predefined q28/s8 ratio is 1.1165726929268889. The gate therefore fails, and no independent production experiment is started.

The PSD nonacceptance inequality also holds strictly on every actual-count row, with minimum coefficient margin 8.9410870662. Strict-negative certificate acceptance is consequently zero analytically. This is not a reconstruction of numerical confidence values from historical scalar summaries and not an empirical coverage test. Numerical UCB values and unrun q28 heuristic outcomes remain unavailable.

For the historical q32/s8 anchor, the six-method conditional-risk comparison can consistently include plain24, standard, the previously run factor-two heuristic, the new certificate inferred analytically, paid fallback and diagnostic ideal. The original/standard/heuristic/fallback/ideal means are respectively .32070737442, .27705583669, .46807932445, .66814036337 and .36940427254; the analytic certificate equals fallback. The heuristic realizes .6696915607 of the reduction available between paid fallback and ideal, while its actual acceptance frequency is .5609944661. These are different quantities. The denominator for net headroom realization is negative (.32070737442 minus .36940427254), so that metric is unavailable, not a positive improvement fraction. Development matrix-cluster uncertainty and prior checking repetitions must not be labeled independent new validation.
