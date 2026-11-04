# General U_sep coverage target and fidelity record

Written before proving the new modules. Scope: a fixed frozen finite real matrix model; no conditional-history lift is claimed. The new certificate will use raw symmetric residual matrices, so neither a supplied norm prior nor the old `FrozenModel` is a public input. Nesting is unnecessary for the endpoint inequality; residual/basis interpretation and query-cost attribution remain separate.

| Status before this work | Informal phrase | Lean term / intended signature | Fidelity |
|---|---|---|---|
| Existing kernel checked | Actual finite coordinate-Rademacher law and quadratic mean/variance | `RademacherModel.cubeLaw`, `quadraticForm_mean`, `quadraticForm_variance` | faithful finite law |
| Existing kernel checked | Matrix Frobenius multiplication bound | `frobeniusSq_mul_le`, `frobeniusSq_transpose` | faithful |
| Existing kernel checked | Independent identical scalar batch mean and variance | `pairBatchMean_mean`, `pairBatchMean_variance` for arbitrary finite scalar observation | faithful; name does not impose paired observations |
| Existing kernel checked | Known-prior disjoint-pair certificate/history lift | `MatrixCertificate.original_known_norm_certificate`, `HistoryCertificate.original_history_certificate` | separate prior result, not a new U_sep proof |
| Existing informal | Candidate-sensitive endpoint, all-pairs sample variance, same-batch observable norm | Section 3 of the user specification | no existing general certificate imported |
| New target | Ordinary sample mean | `sampleMean (s : ℕ) (x : Fin s → ℝ) := (∑ i, x i)/(s : ℝ)` | faithful for `s≥2` |
| New target | Ordinary unbiased sample variance | `sampleVariance s x := (∑ i, (x i-sampleMean s x)^2)/((s : ℝ)-1)` | faithful; denominator explicitly real |
| New target | Actual sample-variance expectation/nonnegativity | `sampleVariance_nonneg`, `sampleVariance_mean` under `2≤s` and the actual product law | faithful; mean/variance not assumptions |
| New target | Product norm squared | `candidateProductSq H g := ∑ i, (∑ j, H i j * sign (g j))^2` | faithful entrywise Euclidean squared norm |
| New target | Product norm moments | `candidateProductSq_mean = frobeniusSq H`; `candidateProductSq_second_le ≤ 3*frobeniusSq H^2` | faithful, no moment hypotheses |
| New target | Norm estimate | `normEstimateSq H s theta w := Finset.univ.fold max 0 (fun i => candidateProductSq H (w i))/theta` | faithful for `s≥2`: every product is nonnegative, so including zero does not alter their maximum; no same-batch estimate instantiated as prior |
| New target | Markov lower confidence bound | probability of `delta_L*S0² > sigma0²` at most `delta_L` | faithful with explicit zero-variance branch |
| New target | Paley–Zygmund miss bound and independent repetition | probability `frobeniusSq Ha > normEstimateSq Ha s theta` at most `(1-(1-theta)^2/3)^s` | faithful with zero-Frobenius branch |
| New target | Coverage | raw symmetric `Ha,H0`; positive real counts `La,L0`; `2≤s`; `0<theta<1`, `0<delta_L<1` imply `P(Delta≤U_sep)≥1-delta_L-epsilon` | faithful fixed model, structural matrices only |
| New target | Joint safety | `P(U_sep<0 ∧ Delta≥0)≤delta_L+epsilon` | faithful joint event; not a conditional-on-acceptance guarantee |
| OPEN unless separately completed | Measurable random-history lift of this new endpoint | not the old known-prior history theorem | unproved new obligation |
| OPEN / separate | QR, floating-point products, oracle ledger refinement, selection among candidates/repeated checks | no execution semantics in these matrix theorems | not covered |

Proof dependence is intended to be acyclic: finite sign law → quadratic moments/Frobenius algebra → product-norm moments; product law → sample mean moments → sample variance expectation; nonnegative expectation → Markov; product-norm second moment → Paley–Zygmund → repeated misses; deterministic endpoint implication + union bound → coverage and joint safety. Any incomplete target will be explicitly recorded rather than supplied as a final-theorem hypothesis.

## Compilation result and scope

All four new modules compiled with exit zero in the pinned Lean 4.32.0 project: `NegativeUSample`, `NegativeUNorm`, `NegativeUProbability`, and `NegativeUCoverage`. The exact `endpointSep_coverage` signature is broader than the requested symmetric-residual case: only candidate symmetry is needed; the baseline's actual quadratic-form variance is used directly. The Markov theorem only needs `delta_L>0`, so the endpoint theorem does not add an unnecessary `delta_L<1` premise. The requested calibration satisfies that range.

The maximum is encoded using `Finset.univ.fold max 0`; for `s≥2` every candidate product is nonnegative and the fold is exactly the maximum of the observed products. The zero candidate norm and zero baseline variance cases are proved in `product_norm_one_miss` and `nonnegative_markov_lower`, respectively; neither divides by zero. The structural wrapper retains nested projectors without any norm prior. The coverage statement is a fixed-frozen-model theorem; the new measurable-history lift remains OPEN.

The skill checker is run separately after compilation; its JSON files record exact elaborated signatures and transitive axioms. Compilation alone is not the final skill-check verdict.

Final status: **LEAN-CHECKED**, faithful fixed frozen-model coverage/safety and actual moments. Combined skill checker PASS and actual-imported signature/axiom audit exit0; no custom axioms or proof holes. The new conditional-history lift remains open.
