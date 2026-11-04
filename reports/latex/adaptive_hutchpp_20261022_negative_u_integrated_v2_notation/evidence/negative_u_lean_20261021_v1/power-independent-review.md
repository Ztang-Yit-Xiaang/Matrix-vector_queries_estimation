# Independent mathematical scope review of the positive-residual endpoint

Reviewed `NegativeUPower.lean` and `NegativeUPowerEndpoint.lean` read-only. No power-module source was edited by this reviewer. This is an informal mathematical audit; the combined Lean checker supplies the separate final formal status.

For the declared frozen five-dimensional two-block matrices, the actual coordinate-sign variances are1+t² andt². The displayed bases remove the large rank-one block while retaining a disjoint rank-one block of amplitude t. The first large-block sign-equality predicate is fair. Under sixteen actual independent checking vectors, a mixed large-block transcript has probability1-2^-15.

The deterministic acceptance argument is valid on0≤t≤1/100: mixed binary sample variance is at least1/4; the small block changes each large-block pair difference by at most a relative factor t, so actual baseline sample variance is at least(1-t)²/4. Candidate product norms are at most2t², hence the same-batch norm estimate is at most10t². The endpoint is therefore bounded by t²/7-(1-t)²/25280<0. The dependent ordered pairs are used in a deterministic sample-variance identity, not treated as independent observations.

Let p be the actual acceptance probability and q=2^-15. The complete selected-final MSE identity from the constructed checking/fresh-final product law becomes

  ((1-p)(1+t²)+p*t²)/140 = (t²+1-p)/140.

The proved power lower bound p≥1-q yields MSE≤(t²+q)/140. The original unchecked baseline has positive actual MSE(1+t²)/158. Its ratio upper bound is(158/140)(t²+q)/(1+t²), increasing in t² because q<1. At t²≤1/10000 its exact maximum is211167/1433743360. This equality was independently checked by rational arithmetic, without a stochastic experiment. The numerical value is approximately0.00014728368123.

Scope: the final useful-positive-residual theorem assumes0<t≤1/100, so the candidate Rademacher variance is strictly positive. It establishes power and a complete fully paid estimator MSE bound for this explicit frozen structural class, using final counts140 and158. It does not establish power for arbitrary small negative gaps, arbitrary residual geometry, arbitrary histories, or the development cohort. The construction/query-count attribution and floating-point/QR/refinement obligations remain separate. No conditional-on-acceptance confidence claim is inferred.

No mathematical unsupported step was found in this mean-MSE inequality chain. Compilation and axiom-audit success must still be read from the final logs, not inferred from this review.
