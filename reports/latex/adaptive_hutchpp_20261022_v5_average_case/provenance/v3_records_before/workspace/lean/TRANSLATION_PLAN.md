# Translation plan: adaptive Hutch++ and the RandNLA project

## Current report and notation — 2026-10-22 (v2 correction)

Use the [notation-v2 report source](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/README.md) and [versioned deliverables folder](../deliverables/UROP_Final_Deliverables_20261022_Negative_U_Integrated_v2_Notation) for the current report correction. The [notation correspondence](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/NOTATION_REGISTER.md) supplies one form for final counts, residuals, checking observations/sample variances and distinct all-pairs/disjoint-pair statistics. The [dated erratum](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/NOTATION_ERRATA_20261022.md) acknowledges the duplicate notation on old pages 7–8 and the missed editorial check. Earlier “current” pointers and dated conclusions below are historical where they differ from this update.

Public Lean names, audited proof packages, experimental figures/data and earlier PDF/ZIP editions are preserved. The [formal-fidelity table](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/STATEMENT_LEAN_FIDELITY.md) distinguishes the existing checked fixed-model result from older interfaces and open history/execution extensions. The completed v2 compilation, all-page notation/layout review and portable-build checks are recorded in the new edition's VALIDATION_RECORD.md. This documentation update introduces no new Lean build, theorem, experiment or oracle query. The [tracker](../UROP_TRACKER.md) remains the scientific source of truth.

The 28-lemma core audit and translation milestones below retain their recorded October 21 scope. They are not a complete inventory of later checked modules: consult the dated negative-U package and the current report fidelity table. Historical compilation statements remain historical; no public type is renamed for prose consistency.


Created: 2026-09-24. Updated against the requested current report: 2026-10-21. Staged design approved by the user in this task.

## Deliverable and source of truth

Build an independent Lean 4 library in `lean/`. Preserve Python experiments and the manuscript. The current primary target is the user-specified 30-page `deliverables/UROP_Final_Deliverables_20260924/report_v5/Final_Detailed_Report.pdf`, title-dated October 15, 2026. Its 17 numbered statements are in `Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20260919/sections/`; this directory now contains October analytical revisions. The September 17 version is historical. Stable identifiers below are source labels, not rendered theorem numbers. Earlier line numbers are September locators, so use the labels and the current PDF register below for new work.

The complete mathematical chain and experiment map are now in `deliverables/Mathematical_Chain_20261021/main.tex` (with the compiled companion PDF and machine-readable `chain_manifest.json`). It preserves a separate dated continuation for the October 19–20 experiments, which do not appear in the requested 30-page report. The historical `manuscript-source.sha256` is retained; current hashes are in `manuscript-source-20261021.sha256`.

The broader project also includes original Hutch++ guarantees, leverage-score sampling, and TurboQuant/QJL. These are follow-on tracks; the 17 adaptive manuscript statements do not constitute all those theories. Empirical findings remain empirical, even after their associated mathematical model is formalized.

## Dependency decision

Use [mathlib](https://github.com/leanprover-community/mathlib4) and [SLT](https://github.com/YuanheZ/lean-stat-learning-theory) on Lean v4.32.0. SLT release v4.32.0 has annotated tag object `4bb0f09283426841c4dbc76f44cfb4d2b7e24922`, which resolves to commit `482a1a56daf792b33afe8cf7f07f127dc0af8640`; the Lake configuration pins the latter commit. SLT declares mathlib v4.32.0, resolved to `81a5d257c8e410db227a6665ed08f64fea08e997`, and `lake-manifest.json` records transitive commits. The initial core imports only mathlib; an installed dependency is not a claim that its entire theorem collection was built or audited.

Alternatives considered: mathlib alone minimizes dependencies but leaves more concentration infrastructure to develop; importing several research libraries increases overlap and version conflicts. [StatsMLlib](https://github.com/Lean-MoDS/StatsMLlib) currently declares v4.33.0 and [HighDimProb](https://github.com/dududuguo/HighDimProb) advertised v4.29.1 in the survey. Keep them as reference implementations until a concrete missing theorem justifies a port. [optlib](https://github.com/optsuite/optlib) is secondary for this estimator-focused manuscript. [JL/QJL](https://github.com/claytomode/johnson-lindenstrauss-lean) belongs to the later quantization track.

Exact candidate APIs confirmed in inspected upstream source include `Matrix.trace_mul_comm`, `Matrix.trace_mul_cycle`, `Matrix.trace_sub`, and `Matrix.trace_one`. The downloaded pinned SLT revision confirms `HansonWright.hanson_wright_inequality_hdp`, `HansonWright.hanson_wright_inequality_hdp_explicit`, and `RMT.matrix_bernstein_inequality_hdp_all`. The explicit Hanson–Wright interface exposes a constant C with numerical lower bounds and positive Frobenius/operator norms; the existential wrapper handles broader cases but places its constant after the fixed matrix parameters. Neither API proves exact quadratic-form moments or the manuscript's specific Cortinovis–Kressner constants by itself.

## Representation and proof contract

- Use natural numbers for dimensions and query counts; prove feasibility before natural subtraction or casts. Empty bases are valid.
- Use real finite matrices, with `Qᵀ * Q = 1`, `P_Q = Q * Qᵀ`, `R_Q = I - P_Q`, and `H_Q(A) = R_Q * A * R_Q`. Keep symmetry and PSD separate.
- Define squared Frobenius and off-diagonal energy explicitly as finite sums; do not accidentally use mathlib's default matrix norm as the spectral norm. Bridge to Euclidean operator norms only with proved equalities.
- Separate algebraic identities from probabilistic interpretations. A theorem about `2 * E / ell` is not yet the MSE theorem.
- First prove fixed-action expectation/moment results. Then prove conditional and random-allocation versions; never advertise a fixed-action result as full adaptive unbiasedness.
- For the bounded-budget setting, use a fixed length probe array indexed up to `m` and indicators `j < ell`, with `1 ≤ ell ≤ m`. Conditional sums then stay finite. If the manuscript's unrestricted integrable random-count statement is retained, it needs its own extension argument and explicit integrability assumptions.
- Freshness, conditional isotropy, independence across final probes, and dependence between paired actions are distinct hypotheses.
- No `sorry`, `admit`, or new mathematical axioms in completed modules. Missing theorems live in this register, not fake proof bodies. Any theorem using an unproved inequality as a hypothesis must be labeled a conditional lemma, not completion of the original claim.
- A theorem is complete only after statement review, successful Lean build, dependency/axiom inspection, and source correspondence. Numerical tests are supplementary and cannot discharge a universal theorem.

## Notation contract and Lean correspondence

The companion's `notation.tex` is the notation register. Use `ell` (ℓ) for final-probe counts, `s` for checking probes, and `σ_x²` for one-probe variance. Conditional estimator risk is `𝓡_ν(A; Q, ℓ) = 2 E_ν(A; Q) / ℓ`, with `ν ∈ {G, R}` the final-probe law. Suppress `A` only while fixed. Population risk `overline{𝓡}_{A,m}(q)` averages over range sketches; its sample-mean estimate carries a hat. Checking probes are `g̃_i`, separate from final probes `g_j`. Centered checking observations are `Y_{x,i}`; `Z_Q` is reserved for signal leakage.

Public Lean parameter names remain unchanged. Their mathematical types and scopes are:

| Lean parameter / module | Mathematical quantity |
|---|---|
| `candidateVariance`, `baselineVariance`, `variance` | One-probe variances `σ_a²`, `σ_0²`, `σ²`; `variance ^ 2` means `σ⁴`, not `σ²` |
| `original`, `paid` in `Chain` | Original count `ℓ_0 = m − c_0` and paid count `ℓ_paid = m − c_pre − s` |
| `candidateProbes`, `baselineProbes` | Comparison counts `ℓ_a`, `ℓ_0`; their risk targets must specify whether the baseline is original or already paid |
| `priorSq`, `priorSq ^ 2` | `M_0²`, `M_0⁴`; `M_0` bounds the residual Frobenius norm |
| `samples` in `ScaleBoundary` | `n_scale`, the number of scale observations |
| `samples` in `Chain.paired_mean_variance_envelope` | `s`, the checking-probe count; the disjoint-pair count is `n_pair = s/2` |

Historical count aliases `D`, `L`, and `L0` mean the corresponding `ℓ`, `ℓ_paid`, and `ℓ_0`; do not introduce them in new mathematical prose. In the inference and policy sections, moments and probabilities are conditional on pre-checking information `𝓕` unless another conditioning field or an unconditional statement is explicit. Two already-paid choices both use `ℓ_paid`; comparing a paid candidate to the original unstarted baseline instead uses `ℓ_paid` and `ℓ_0 = m − c_0`.

## Theorem-by-theorem register

Implementation status is recorded in `VALIDATION.md`: the original 20 and eight new supporting lemmas are compiled and axiom-audited. They are not all 17 complete manuscript statements. Locations below refer to the canonical manuscript's `sections/` directory; stable labels are authoritative because the text has changed since the initial plan. The original fingerprints remain historical; current fingerprints are separate.

| ID and source | Target module / proof pieces | Dependencies and assumptions to preserve | Acceptance criterion |
|---|---|---|---|
| T1 `preliminaries.tex:42` | `Accounting`: retained pilot, charged sketch/basis calls, residual feasibility | `B ≤ q`, `r ≤ q`, positive residual count; accounting model, not execution verification | Sum disjoint costs; prove full-rank specialization and rejected-call cost |
| T2 `preliminaries.tex:87` | `Projection`, `Moments`, `Adaptive/Unbiasedness` | Orthonormal Q; trace cyclicity; conditional isotropy; measurable random Q and ell; integrability | Conditional expectation equals trace, then unconditional expectation; track bounded-budget restriction separately |
| T3 `preliminaries.tex:126` | `Moments/Rademacher`, `Moments/Gaussian`, `Adaptive/Risk` | Symmetric residual; exact second/fourth coordinate moments; conditional independence; T2 | Both exact conditional MSE formulas and total expectation; zero/diagonal branches |
| T4 `allocation.tex:27` | `Allocation`: success/failure identities and strict benefit thresholds | ℓ > 2 or ℓ > 1; E > 0 for ratios; E ≥ 0 for nonnegativity; unchanged projector on failure | Prove identities and equivalent inequalities; link scalar risk to T3 later |
| Ideal corollary `allocation.tex:73` | `Allocation/IdealTail` | Ordered PSD eigenvalues, ideal Gaussian/Frobenius model only; feasible adjacent grid; 0 < eta < 1 | Marginal substitution, nonincreasing numerator, strict unique step knee; exclude eta = 0 uniqueness |
| T5 `capture.tex:3` | `Capture/StructuredEnergy` | Orthonormal U and Q; projector identities; finite trace/Frobenius algebra | Residual decomposition and all three exact energy terms |
| T5b `capture.tex:32` | `Capture/GraphAngle` | q = k; invertible signal block; equality of sampled and graph ranges; Q orthonormal | Exact spectral-norm formula; handle empty/zero block cases explicitly; no square equality claimed for oversampling |
| T6 `capture.tex:64` | `Capture/InvisibleDirection` | Symmetric A; unit w; Aw = w; Sᵀw = 0; Q spans AS | Orthogonality, residual eigenvector, both transcript identities; PSD eigenvalue replacement as separate step-model lemma |
| T7 `certification.tex:42` | `Statistics/SampleVariance` | iid observations, s ≥ 2, finite fourth central moment | Unbiasedness, exact variance, pair-sum identity, both Hoeffding components, and degeneracy of h2 |
| T8 `certification.tex:122` | `Statistics/PairedDifference` | T7; positive fixed denominators; common probes; no between-action independence | Unbiased difference, paired U-statistic representation, exact covariance correction |
| T9 `certification.tex:152` | `Certification`, later `Certification/Probability` | Joint event, fixed finite candidate set, measurable selected index; unchanged feasible fallback risk | Pointwise chain first; then probability of accept-and-harmful ≤ delta; directed variance threshold |
| T10 `certification.tex:201` | `Allocation`, later `Certification/Budget` | Positive original/paid budgets and baseline variance; T3 for risk interpretation | Exact fallback ratio, candidate benefit iff, sunk-cost ledger; zero baseline variance handled without division |
| T11 / current Proposition 6.1 | `Confidence/Chebyshev` | T7 plus T14's proved fourth-moment bound 15; two-action union bound, δ_joint/2 each | Coverage with sqrt(2[14+2/(s−1)]/(s δ_joint)); radius 4.192928 > 1 on grid 2…32 at δ_joint = 1/20. Bound 81 is historical |
| T12 / current Proposition 6.2 | `Confidence/ComponentCantelli` | Centered Y = X−μ; variance σ² > 0; actual K = μ₄/σ⁴; V = Y²/σ²; iid observations; Cantelli; T14 for K−1 ≤ 14 | Prove exact-K bound (K−1)/(K−1+s t²) and conservative floor 14/(14+s t²)>7/23 for 0<t<1,s≤32; this is one component, not full sample variance. Truncation is historical |
| T13 / current Theorem 6.3 | `Chain`, then `Confidence/StructuralPrior` | T3, T7, T14; nested projectors; pre-checking finite norm prior; even checking batch; independent pairs; centered L2 triangle; Cantelli | Per-pair envelope 32 M0⁴(1/ell_a+1/ell_0)², mean envelope 64/s, radius 8 M0²(1/ell_a+1/ell_0)sqrt((1−delta)/(s delta)), zero-prior branch. Scalar constant steps checked; probabilistic/geometric inputs pending |
| T14 `technical.tex:3` | `Moments/FourthChaos` | Symmetric zero-diagonal nonzero C; iid coordinate signs; even-degree edge enumeration | Exact coefficients 48, -96, 32, then trace/norm bound and factor 15; do not transfer to degree-four paired statistic |
| T15 / current Proposition A.2 | `ScaleBoundary`, later `Confidence/Scale` | T7, σ_scale² > 0, actual K_scale = μ₄,scale/σ_scale⁴ ≥ 1, n_scale ≥ 2, 0 < δ_scale < 1 | Square-root radius equivalence, strict inequality boundary; first feasible n_scale = 42 at input K_scale=3, hence 84 probes for two-probe observations. Actual kurtosis is not observed merely by defining it |

Current rendered mapping: T1→Proposition 2.1; T2→Theorem 2.2; T3→Theorem 2.3; T4→Proposition 3.1; ideal→Corollary 3.2; T5/T5b→Lemmas 4.1/4.2; T6→Proposition 4.3; T7→Lemma 5.1; T8/T9/T10→Propositions 5.2/5.3/5.4; T11/T12→Propositions 6.1/6.2; T13→Theorem 6.3; T14→Lemma A.1; T15→Proposition A.2.

The new `RandNLA.Chain` also proves scalar paid-policy mixture/regret identities. Given conditional acceptance probability p and frozen one-probe variances σ_a² and σ_0², both already-paid choices use ℓ_paid. The policy risk is ((1−p)σ_0²+p σ_a²)/ℓ_paid once the conditional-risk/tower argument is proved. Its improvement threshold against the original unstarted baseline is p(σ_0²−σ_a²)>σ_0²(1−ℓ_paid/ℓ_0). The scalar Lean lemmas verify the algebra, not the probability interpretation, usefulness of an acceptance rule, or complete-policy coverage.

## Implementation milestones

1. **Reproducible core (this implementation):** pinned dependencies, explicit build instructions, accounting, exact projector trace splitting, T4/T10 scalar identities, T9 pointwise core, T15 squared-radius arithmetic, and axiom reporting. Include clear partial-completion labels.
2. **Deterministic geometry:** trace splitting; structured residual energy; invisible-direction witness; ideal spectral marginals. Only then tackle graph-angle equality using spectral/SVD infrastructure.
3. **Probability foundations:** finite product Rademacher space, quadratic-form expectation and variance, Gaussian moments, sample means. Complete fixed-action T2/T3. Next complete sample variance T7 and covariance T8.
4. **Adaptive assembly:** measurable action selection and random residual count, conditional freshness, total expectation, and joint-event safety. Close full T2/T3/T9 with exact scope recorded.
5. **Confidence and moments:** T14 combinatorial fourth moment; current T11/T15 preserving actual kurtoses K_x and K_scale and using the proved bound 15 only for numerical envelopes; current T12 direct component Cantelli calculation; current T13 prior radius with constant 32. Earlier 81/truncation/164 derivations remain historical. Prove the geometry, moment identities, independence, and Cantelli inputs before interpreting the checked scalar constant chain as the full theorem.
6. **Experiment-driven continuation:** formalize the fixed-width population objective with the rank-aware denominator inside expectation, cap/near-optimum definitions, the exact rank-one sign-sketch counterexample, and finite-minimum distortion transfer. The October 19–20 evidence motivates but does not establish range-capture distortion bounds or an online selector. The central missing complete-policy link is useful observable acceptance with enough weighted variance reduction to repay information costs.
7. **Whole-project extensions:** (a) original Hutch++ randomized range-finder and high-probability complexity guarantee; (b) leverage sampling: first Gram-matrix unbiasedness with rows scaled by 1/sqrt(s p_i), then subspace embedding/least-squares error, treating replacement rules explicitly; (c) QJL/TurboQuant, beginning with reviewed external JL/QJL statements. Inventory exact local claims before promising completeness for these tracks.

## Validation and maintenance

Run `lake build` for the core and `lake env lean Audit.lean` for public theorem dependencies. Allow only standard foundational axioms (`propext`, `Classical.choice`, `Quot.sound`) in completed declarations. Check the local source for proof holes and unsafe proof shortcuts. Build upstream concentration modules separately before adding an adapter; successful dependency resolution alone is insufficient. Preserve commit pins, build outcomes, scope limitations, and mapping updates in `VALIDATION.md` and `UROP_TRACKER.md`.

Before every completion label, compare every original conclusion and assumption to the Lean statement: sublemmas are partial; finite-grid proofs are finite-grid proofs; accepting a risk bound as a hypothesis does not prove that bound. Formal matrix objects do not impose dense allocations on the Python implementation. This library does not yet prove floating-point numerical stability or Python-to-Lean refinement.
