# Target and signature fidelity — before new proofs

Date: 2026-10-21 (America/Chicago). This file records intended statements, not completion claims.

## Existing scope

| Category | Informal statement / actual interface | Status at entry |
|---|---|---|
| Existing kernel-checked | `RandNLA.MatrixCertificate.original_known_norm_certificate (m : FrozenModel ι) (b : OriginalComparison) (δ : ℝ) (0<δ) (δ<1)`; coverage and joint acceptance/harm for the **disjoint-pair** average and valid **prechecking known norm** | Checked previously; preserve and regression-build |
| Existing kernel-checked | `paid_known_norm_certificate`, same prior/statistic, both comparison counts already paid | Checked previously |
| Existing kernel-checked | `frozenTraceEstimator_mse`: actual independent finite fresh sign law, fixed orthonormal basis, MSE=quadratic-form variance/final count | Checked previously; useful for policy construction |
| Existing kernel-checked | `original_history_certificate`, `paid_history_certificate` and procedure transport | Known-prior/disjoint-pair history lift only |
| Existing informal | all-pairs variance/covariance formulas, baseline same-batch norm endpoint, scalar-range endpoint | No new Lean claim implied by the old imports |
| Existing informal | proposed candidate-norm/baseline-lower-bound endpoint `U_sep` | Audited proposal; first formalization target |
| Existing development evidence | 48 matrices / 3072 paths; strict ideal improvement permits only 1/2/4/4 checks for q24/26/28/32 | Saved data only; no experiment authorized |

## New intended interfaces and fidelity obligations

| Target | Intended Lean objects / hypotheses / conclusion | Classification if completed |
|---|---|---|
| Checking law | `Fin s → SignCube ι`, product of the existing finite coordinate-sign `cubeLaw`; fixed symmetric `H0,Ha`; `2≤s` | Faithful fixed frozen model; nesting not needed for coverage |
| Sample statistic | `(∑i (X_i - (∑j X_j)/s)^2)/(s-1)`; nonnegative; expectation exactly actual one-probe variance | Faithful; all pairs are dependent, not extra samples |
| Candidate product moments | `V(g)=∑i (∑j Ha i j * sign(g j))²`; `E V=∑ij Ha_ij²`; `E V²≤3(∑ij Ha_ij²)²` from finite sign law | Faithful; no supplied norm/moment bound |
| Observable norm event | `Mhat²=max_i V(g_i)/θ`, `0<θ<1`; failure ≤`(1-(1-θ)²/3)^s` | Faithful, including zero matrix; no conditioning on observed norm |
| Baseline lower event | `δL*S0²≤σ0²`, failure ≤δL for `0<δL<1` | Faithful, including σ0²=0 without division |
| Coverage | `Δ=σa²/La-σ0²/L0≤2*Mhat²/La-δL*S0²/L0` with probability ≥`1-δL-eps`; `La,L0>0` | Fixed-model only until an actual history lift is separately built |
| Joint safety | `P(U_sep<0 ∧ 0≤Δ)≤δL+eps` | Faithful; never a harm-given-acceptance claim |
| Exact example | Actual `Fin 3` matrix/bases and checking law; `S0²=4k(16-k)/(16*15)`; coverage every transcript and `P(U<0)=1-2^-15` | Specific instance, not generic power |
| Complete paid policy | Product of checking law and **independent** 140-probe final law; choose candidate iff strict negative endpoint, otherwise baseline; squared error integrated over both arrays | Faithful example policy only once the actual selection event and matrix risks are connected |
| Nonzero residual power | Declared structural class with actual `σa²>0`, explicit residual-size/gap assumptions and event probability | State informal vs Lean status separately; assumptions define power class, never endpoint inputs |
| Paired contrast | Ordered/all-unordered-pair average of `((Xa_i-Xa_j)²/La-(X0_i-X0_j)²/L0)/2` equals sample-variance contrast; expectation Δ | Algebra and probability must be distinguished |

## Audit before proof

The proposed U_sep proof is valid informally: unbiased nonnegative sample variance plus Markov, product-norm second/fourth moments plus Paley–Zygmund and independent repetitions, the actual Rademacher variance ≤ twice squared Frobenius norm, then a union bound. No independence of the two confidence events is used. Nesting is relevant to the research action interface, not to this bound. Zero variance and zero product norm require separate branches. Fixed positive real denominators avoid Lean's division-by-zero convention.

The final public coverage theorem may not retain `FrozenModel.M`, supplied moment inequalities, coverage, or negativity premises. An intermediate theorem with such analytic premises must be labeled a reduction and cannot be advertised as the matrix certificate.

## Obligations that remain distinct

- Measurable random history and actual procedure transport for this **new** endpoint.
- General selected-final estimator construction versus the explicit frozen example.
- Floating-point/QR/rounding stability and observable conservative rounding.
- Executable oracle accounting: acquisition of full Ag and cached AQ, no free reconstruction from scalar logs.
- Multiple candidates, repeated checks or post-check parameter choice need simultaneous/sequential control.
- Literature boundedness/range constants and real n=16 endpoint values, not 120 independent pair observations.
- Practical cost gate: the current norm-proof allowance needs at least 8 checks at 95%, incompatible with 1/2/4/4 check headroom on the saved development action set. This is a bound on the allowance, not actual failure probability.

Per-agent fidelity documents and final public-signature/axiom registers will refine these intended signatures and report actual completion.

## Prior-free project interface (before its proofs)

`StructuralActions` will retain the symmetric A, actual orthonormal Q0/Qa and nested residual projectors, but have no norm field. `ChargedBudget` will expose m,c0,c_pre,s with s≥2, c0≤c_pre and c_pre+s<m; its derived original/paid counts will be positive and satisfy both ledgers. Its certificate will instantiate the raw endpoint theorem with the actual residual matrices, and a separate equality will identify Delta with the difference of actual fresh-final MSEs. Nesting is retained by the interface and unused by this particular coverage argument. A real-matrix-vector identity will verify reconstruction from Ag and cached AQ; it will not assert that an implementation acquired either input for free.
