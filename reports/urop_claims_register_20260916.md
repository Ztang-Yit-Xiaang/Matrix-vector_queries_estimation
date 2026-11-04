# UROP claim register — September 16, 2026

**Current clarification, October 15, 2026:** Active exposition uses consistent $\ell,k,\Delta$, explicit pair-kernel substitution and direct component Cantelli. The existing degree-two moment bound 15 sharpens joint Chebyshev and the prior-based variance constant; original 81/truncation/164 numerical records remain historical, not recomputed. Current proof claims and old experiment provenance are distinguished below. Old notation may remain in the historical-claim column as a quote; current dispositions use $k$ for dominant rank.


This register supports the [current consolidated report](urop_theorem_proof_report_20260917.md). It records corrections to the [historical progress draft](urop_research_progress_report_aug2026.md); no historical experiment is overwritten. “Unverified here” does not mean false, but excludes the claim from the current report's central evidence.

| Historical wording or possible misreading | Current disposition | Supporting source |
|---|---|---|
| A numerical moment envelope is the exact kurtosis | Define actual $K=\mu_4/\sigma^4$; retain the sample-variance equality and state known inequalities only when needed | [Current exact-K clarification](../../../archive/revisions/Kurtosis_Revision_20261014/README.md) |
| Unknown $\sigma^4$ by itself blocks relative Chebyshev certification | It cancels in the relative calculation; a computable radius still needs justified knowledge of $K$ | [Updated sample-variance proof](../docs/proof_rademacher_sample_variance_confidence.md) |
| A relative radius above one removes every variance lower bound | It blocks the finite candidate variance upper bound through this inversion; $S_0^2/(1+\varepsilon)$ remains a valid baseline lower bound | [Updated Phase 1C report](rademacher_sample_variance_confidence_phase1c.md) |
| The direct component upper-bound floor 7/23 lower-bounds actual failure or controls full sample variance | Neither follows: it diagnoses only $14/(14+st^2)$ on the stated grid; the sample-mean correction still needs control | [Current sample-variance proof](../docs/proof_rademacher_sample_variance_confidence.md) |
| The norm-prior constant must remain 164 because signed differences have degree four | The existing marginal degree-two bound 15 yields variance multiplier 8 and per-pair constant 32; the signed difference's generic fourth-moment factor remains 6561 | [Current structural proof](../docs/proof_structural_paired_difference_confidence.md) |
| Adaptive Hutch++ uniformly improves on Standard | Not established; retain both observed gains and failures | [Coordinate audit](coordinate_gate_failure_audit_20260916.md) |
| $q+r+\ell=m$ can always be replaced by $m-2q$ | Only when $r=q$; attempted queries and accepted rank differ | [Rank-aware proof](../docs/proof_rank_aware_risk.md) |
| A universal pilot “horizon law” is $b\ge1.33r_\star$ | No verified universal theorem found in the reviewed sources; do not present as proved | [Current mechanism audit](coordinate_gate_failure_audit_20260916.md); historical draft is the located source of the numerical claim |
| Pilot extrapolation errors universally explode by $10^{10}$ | Retain model-conditional sensitivity theory; that specific empirical magnitude is unverified here | [Exponential sensitivity proof](../docs/proof_exponential_sensitivity.md) |
| Oversampling always moves the optimum by exactly $+1$ | Finite empirical means show $+1$ in the frozen small-tail regime; other regimes differ | [Original mechanism audit](q_rank_vs_realized_risk_mechanism.md) |
| The worst 1% always carry 99.9% of risk | Contributions depend on rank, probe law, and regime; quote per-case evidence | [Tail table and uncertainty](q_rank_vs_realized_risk_mechanism.md) |
| One extra column completely eliminates catastrophic failure | Not a guarantee; current discrete signal-rank failure occurs at $q-k=3$ | [Coordinate audit](coordinate_gate_failure_audit_20260916.md) |
| Correct numerical rank certifies signal capture | Refuted by signal rank four with accepted rank eight | [Exact rational witness](../results/coordinate_gate_failure_audit_20260916/exact_nullspace_witnesses.json) |
| 960,000 Phase 1A rows prove statistical safety | Empirical selective-rule evaluation, with repetitions clustered within frozen paths | [Phase 1A](direct_rademacher_risk_certification_phase1a.md) |
| $c_{\rm pre}=\max(q_a+r_a,q_0+r_0)$ for any architecture | Only the nested shared-prefix architecture; otherwise use committed query count | [Phase 2A accounting clarification](paired_rademacher_risk_difference_phase2a.md) |
| Abstention restores the unstarted baseline | Spent construction/certification queries remain spent | [Budget-aware emulation](direct_rademacher_risk_certification_phase1b_budget.md) |
| $D_{s,\kappa}>0.8187$ means actual failure probability exceeds 81.87% | It is a lower bound on this method's probability upper bound, showing bound vacuity | [Phase 1D](rademacher_linear_projection_no_go_phase1d.md) |
| Data-only certification is universally impossible at $s\le32$ | Only the audited explicit routes have been shown vacuous | [Phase 2B](paired_rademacher_difference_confidence_phase2b.md) |
| Pairing provably reduces variance by 84.9% in general | Covariance identity is exact; 84.9% is a conditional empirical aggregate | [Phase 2A](paired_rademacher_risk_difference_phase2a.md) |
| Pairing is equally effective on catastrophic paths | Not supported: recorded catastrophic mean ratio 0.899565 versus ordinary 0.111635 | [Phase 2A strata](paired_rademacher_risk_difference_phase2a.md) |
| A cyclic shift is an independent comparator | It is shifted/decorrelated; the sum-of-variances formula is the exact independence benchmark | [Phase 2A](paired_rademacher_risk_difference_phase2a.md) |
| The old displayed $3^{4/2\times2}$ proves the factor 6561 | That displayed arithmetic is wrong; the audited norm factor is 9, and $9^4=6561$ | [Phase 2B theorem summary](paired_rademacher_difference_confidence_phase2b.md) |
| A finite norm-prior radius proves practical usefulness | It needs a valid supplied prior and nesting; useful acceptance remains open | [Corrected Phase 2C](structural_paired_difference_confidence_phase2c.md) |
| The degree-two kurtosis bound sharpens degree-four signed pairs automatically | Different random variables and polynomial degrees; no such substitution justified | [Corrected Phase 2C](structural_paired_difference_confidence_phase2c.md) |
| $K=3,\delta=0.05$ gives $n=41,s=82$ | Strict feasibility begins at $n=42,s=84$ | [Exact boundary](structural_paired_difference_confidence_phase2c.md) |
| The two-stage gate solves the certification tax | It avoids a separate certification batch but is an uncertified heuristic | [Budget tradeoff](direct_rademacher_risk_certification_phase1b_budget.md), [gate failure](coordinate_gate_failure_audit_20260916.md) |
| Falling back to $q_0$ proves MSE equivalence | Same allocation does not establish identical basis quality or pathwise risk | [Recovery audit](recovery_audit_20260914.md) |
| Trigger consistency proves rotational invariance | Only finite-grid trigger rates were observed | [Orientation audit](haar_orientation_audit.md) |
| “Gaussian Hutch++” is an all-Gaussian rotation-invariant control | Gaussian range sketch, Rademacher residual probes, and a different allocation | [Implementation diagnosis](coordinate_gate_failure_audit_20260916.md) |
| Diagonal input implies diagonal randomized residual | False in general; $RAR$ can have substantial off-diagonal energy | [Coordinate proof and example](coordinate_gate_failure_audit_20260916.md) |
| Contrast 5 guarantees detection or guards against missing modes | Development-grid heuristic; the failing pilot has contrast approximately 69,077 | [Coordinate audit](coordinate_gate_failure_audit_20260916.md) |
| Neural Hessian results are a real-data ten-class PSD benchmark | Synthetic labels 0/1, ten model outputs, Hessian not assumed PSD | [Recovered Hessian report](pytorch_hessian_benchmark.md) |
| Effective rank strictly determines crossover, with universal $3.5$–$4.2\times$ gain | Not established; particular older real-data values require a separate provenance check | Historical draft and [current report](urop_theorem_proof_report_20260917.md) |
| 49.1% headroom or 45.3% median-error reduction is a general MSE improvement | Metric/setup specific; not promoted to the central current conclusion | Historical draft; current report uses identified recovered MSE/conditional-risk tables |
| Eight illustrations mean the report/poster is publication-ready | Historical illustrations need source/claim validation; no new figure certification is claimed | [Current figure policy](urop_theorem_proof_report_20260917.md) |

## Preservation and review scope

The historical Markdown body is retained unchanged beneath a superseded-status banner. Existing PDFs, LaTeX, HTML, source, tests, and result files are not regenerated in this documentation cycle. The new report is a consolidation of the reviewed local evidence, not a fresh audit of every historical notebook or external paper. Where a quantitative claim has not been traced sufficiently, it is labeled rather than promoted.

The historical register cycle changed no scientific threshold or empirical result. The October 15 current-exposition revision separately derives the sharper 32 constant from the existing moment lemma, without changing any frozen experiment, numerical implementation or external-validation claim.
