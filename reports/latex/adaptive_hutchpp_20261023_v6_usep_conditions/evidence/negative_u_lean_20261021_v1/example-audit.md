# Exact-removal example: mathematical audit and formalization boundary

## Audit before formal proof

The exact-removal claim survives the zero-variance and strict-acceptance checks. In coordinate labels0,1,2, set u=(1,1,0)/sqrt2, Q0=e2, Qa=[e2,u], and A=uuᵀ+e2e2ᵀ. The residuals are H0=uuᵀ and Ha=0. Q0 and Qa are orthonormal, and the candidate contains the baseline basis. Thus X0=(g0+g1)²/2 equals2 when the two signs match and0 otherwise; each case has probability1/2 under the actual coordinate product law. Xa is identically0. The Rademacher variances are1 and0.

For sixteen iid shared sign vectors and k high baseline values, the ordinary sample mean is k/8. Direct expansion gives S0²=4k(16-k)/(16·15). The specialized endpoint is -S0²/(40·158), and Delta=-1/158. Because S0²≤16/15<40, coverage holds on every transcript. Strict negativity requires0<k<16. Its complement consists of the disjoint all-high and all-low events, each of probability2^-16 by the actual product law. Therefore acceptance probability is exactly1-2^-15. This is a power result for this example, separately from its coverage result; it says nothing about arbitrary beneficial matrices.

## Complete selected-final policy

The checking array is paired by a product measure with an independent fresh array of140 coordinate-sign vectors. The selected estimator uses Qa exactly when the strict endpoint is negative; otherwise it uses Q0 with140 final vectors. Both actions remain unbiased. Its mean squared error is the integral of the actual estimator's squared error over this joint law, not an assumed conditional-risk formula. Qa has MSE0 and Q0 has paid MSE1/140, so the joint MSE is2^-15/140=1/4587520. The original unchecked baseline separately uses158 fresh probes and has MSE1/158. The exact ratio is79/2293760.

The generic mixture theorem lives in `NegativeUPolicy.lean`; the example instantiation must establish the actual checking law, endpoint event, matrix residuals and both variances before applying it. `NegativeUExampleBridge.lean` identifies the specialized endpoint exactly with `NegativeU.endpointSep`, including its computed same-batch norm maximum and ordinary sample statistic. No known norm prior is introduced.

## Formal modules and division of scope

- `NegativeUExampleLaw.lean`: sixteen actual independent repetitions and exact fair-predicate mixing probability; compiled.
- `NegativeUExampleStatistics.lean`: actual binary observations, sample mean, sample variance, count formula, nonnegativity, upper bound and strict positivity criterion; compiled.
- `NegativeUExample.lean`: exact-real3D matrix geometry, actual scalar coordinate-sign law, marginal variance and fair-high probability; compiled successfully; see the final checker status below.
- `NegativeUExampleEndpoint.lean`: actual3D checking array and statistic, pointwise coverage, acceptance probability, and independent selected-final MSE; compiled successfully; see the final checker status below.
- `NegativeUExampleBridge.lean`: identifies the example with the general `U_sep` definition and transfers exact acceptance and complete policy ratio; compiled successfully; see the final checker status below.

This document's final status must be read together with actual checker logs. A source file containing a proposed theorem is not evidence of a proof until the build and skill checker exit0. The generic norm-detection confidence theorem is checked separately in NegativeUCoverage; the new arbitrary-history lift remains open. Exact real matrix identities do not validate floating point multiplication, QR, rounding or an executable oracle ledger. No stochastic experiment or matrix-vector experiment is run.

## Verification checkpoint

All five example modules compile successfully in the pinned Lean4.32.0 project. `example-endpoint-build.log` and `example-bridge-build.log` have empty compiler output and successful exit0; `example-build-checkpoint.json` records source hashes and compiled-object presence. The root agent will run the skill's single combined checker over exact copies of all new source modules, including these five, to print exact signatures and inspect every transitive axiom. Consult the combined checker log for final `LEAN-CHECKED` status; successful source builds alone are not described as the full skill check.

Final status: **LEAN-CHECKED**. The combined exact-source skill audit and actual-imported signature/axiom audit both exit0; every example declaration, including residual_projectors_nested, is included. The source snapshot and main types were inspected; only the three standard axioms occur.
