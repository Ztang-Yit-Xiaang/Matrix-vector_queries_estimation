# Negative U research outcome

Research specification: October 21, 2026. Completion: October 22, 2026, America/Chicago. The directory retains the specification's requested date. **Lean status: LEAN-CHECKED** for the fixed-model results stated below. The pinned aggregate build and updated skill checker both exit 0; all 250 new declarations pass exact-signature/transitive-axiom inspection using only `propext`, `Classical.choice`, `Quot.sound`. All 2,608 protected files are unchanged. Exact evidence is in `VALIDATION.json`.

## What the new bound says

For a fixed frozen finite coordinate-Rademacher model, define

\[
\widehat M_a^2=\theta^{-1}\max_{1\le i\le s}\|H_a g_i\|^2,
\quad S_0^2=\frac{\sum_i(X_{0,i}-\overline X_0)^2}{s-1},
\quad U_{\rm sep}=\frac{2\widehat M_a^2}{\ell_a}-\frac{\delta_L S_0^2}{\ell_0}.
\]

The intended counts are \(\ell_0=m-c_0>0\) for the original unchecked baseline and \(\ell_a=\ell_{\rm paid}=m-c_{\rm pre}-s>0\) for either selected paid action. Let \(\Delta=\sigma_a^2/\ell_a-\sigma_0^2/\ell_0\). This is a difference of conditional fresh-final MSEs, not realized squared error.

**PROVED, fixed frozen model:**

\[
P\{\Delta\le U_{\rm sep}\}\ge1-\delta_L-
 \left[1-\frac{(1-\theta)^2}{3}\right]^s,
\qquad
P\{U_{\rm sep}<0\ \text{and}\ \Delta\ge0\}\le\delta_L+
 \left[1-\frac{(1-\theta)^2}{3}\right]^s.
\]

The actual public entries are `RandNLA.NegativeU.endpointSep_coverage`, `endpointSep_joint_safety` and `endpointSep_coverage_sixteen`. The endpoint uses the same checks for the norm maximum and baseline variance; it is never passed to a known-prior model. The two confidence events need not be independent. Candidate symmetry, positive final counts, \(s\ge2\), \(0<\theta<1\) and \(\delta_L>0\) suffice for the raw theorem. The application chooses \(\delta_L<1\) and a total allowance at most .05. Baseline symmetry and nesting are retained in the structural Hutch++ interfaces, although this particular coverage proof does not need them.

At \(s=16,\theta=1/5,\delta_L=1/40\), the exact lower bound is

\[
1-\frac1{40}-\left(\frac{59}{75}\right)^{16}
=0.9534894273614812\ldots>0.95.
\]

It is **less than .9535**. “Approximately 95.35%” is a rounded description, not a literal lower bound of 95.35%. The general safety conclusion is joint acceptance and harm, not \(P(\Delta<0\mid U<0)\ge1-\delta\).

## The proof chain actually checked

`NegativeUSample` defines the ordinary sample statistic, proves nonnegativity and derives \(E S_0^2=\sigma_0^2\) under the actual iid finite law. `NegativeUProbability` proves the Markov lower-bound event, including variance zero by almost-sure zero rather than division by zero.

`NegativeUNorm` derives \(E\|Hg\|^2=\|H\|_F^2\) and \(E\|Hg\|^4\le3\|H\|_F^4\) from the actual sign law and Gram-matrix algebra. Paley–Zygmund is proved, independent repetition is established by the product-law rectangle formula, and the zero-Frobenius branch has no misses. The actual quadratic-form variance is at most twice squared Frobenius norm. A deterministic intersection implication and union bound complete coverage. These moments, event bounds and useful acceptance are not supplied as final-theorem hypotheses.

`NegativeUInterface` supplies actual orthonormal-basis/nested-action and charged-budget records with no norm field. It identifies the target with actual fresh-final MSE differences and verifies the exact-real product identity

\[
H_a g=R_a[Ag-(AQ_a)(Q_a^Tg)].
\]

The input/cost ledger explains when these full products are already available. Old scalar summaries alone do not provide them.

## Coverage and power are separate in the exact example

For the specification's \(u=(e_1+e_2)/\sqrt2\), \(A=uu^T+e_3e_3^T\), \(Q_0=e_3\), \(Q_a=[e_3,u]\), the explicit matrices, orthonormal bases, residual identities and actual sign law give \(H_0=uu^T,H_a=0\), \(X_0\in\{0,2\}\) fairly, \(\sigma_0^2=1,\sigma_a^2=0\). With the fully charged counts 158 and 140, \(\Delta=-1/158\).

**PROVED:** if k of the 16 actual baseline observations equal 2,

\[
S_0^2=\frac{4k(16-k)}{16\cdot15},\qquad
U_{\rm sep}=-\frac{S_0^2}{40\cdot158}.
\]

Coverage holds on **every** transcript. Separately, strict acceptance is exactly \(0<k<16\), with probability \(1-2^{-15}=32767/32768\). This is an exact probability for this instance, not an experiment or generic acceptance rate.

**PROVED, complete selected paid policy:** `NegativeUPolicy` constructs an estimator on the product of the checking law and an independent fresh-final sign law. Selection reads the checking coordinate only. The policy uses Qa on strict negative U and otherwise Q0, both with 140 final probes. Actual squared error is integrated over both arrays. Its mean is trace(A), its MSE is \(2^{-15}/140=1/4587520\), and its ratio to the original baseline MSE \(1/158\) is exactly

\[
\boxed{\frac{79}{2293760}.}
\]

The main example declarations are `U_sep_coverage_probability`, `U_sep_acceptance_probability` and `U_sep_complete_policy_mse_ratio` in `RandNLA.NegativeUExample`. The bridge proves identity with the general `endpointSep`; the policy claim is not inferred from confidence coverage.

## Positive residual variance: explicit structural class

Let \(u=(e_1+e_2)/\sqrt2\), \(v=(e_3+e_4)/\sqrt2\), \(w=e_5\), and take

\[
A=uu^T+t vv^T+ww^T,\quad Q_0=w,\quad Q_a=[w,u],\quad0<t\le1/100.
\]

Then \(H_0=uu^T+t vv^T,H_a=t vv^T\), \(\sigma_0^2=1+t^2\), \(\sigma_a^2=t^2>0\), and the paid candidate strictly improves the original baseline. The parameter t defines the power class; it is not an endpoint input or supplied norm prior.

On the event that both values of the large-block sign bit appear among the 16 checks,

\[
S_0^2\ge(1-t)^2/4,\quad\widehat M_a^2\le10t^2,
\quad U_{\rm sep}\le t^2/7-(1-t)^2/25280<0.
\]

The formal target in `NegativeUPowerEndpoint` is the resulting probability **lower bound** \(P(U_{\rm sep}<0)\ge1-2^{-15}\), and the actual selected estimator's complete paid-policy MSE **upper bound**

\[
\frac{\operatorname{MSE}_{\rm policy}}{(1+t^2)/158}
\le\frac{79}{70}\frac{t^2+2^{-15}}{1+t^2}
\le\frac{211167}{1433743360}=0.0001472836812\ldots<1.
\]

The intermediate t-dependent ratio above follows by dividing the checked MSE upper bound by the checked positive original-baseline MSE; it is not a separately named Lean theorem. The uniform final rational bound is directly the conclusion of `complete_selected_policy_mse_ratio_le` and `useful_positive_residual_class`.

**PROVED / LEAN-CHECKED:** `useful_positive_residual_class` verifies the stated positive-variance, strict-improvement, acceptance-lower-bound and complete-MSE-upper-bound conjunction. The stronger converse showing exact acceptance and exact policy equality for this class is derived informally in `LITERATURE_AND_POWER.md`; it is deliberately distinguished from the lower/upper bounds formalized here. The construction history is frozen; randomized generation or retry costs are not averaged into this conditional example analysis.

The power assumption is strong: a very small retained non-diagonal block and a large removed block with explicit coordinate geometry. No claim is made about detecting every arbitrarily small negative Delta from 16 observations. A nonzero diagonal candidate can have zero scalar variance while retaining a positive norm penalty; zero residual matrix is a stronger property than zero Rademacher variance.

## Alternatives and literature

| Endpoint | Main feature | General Lean scope here | Exact-removal behavior |
|---|---|---|---|
| Old baseline-norm all-pairs U | Common baseline scale controls the confidence radius | Existing informal note; old public Lean certificate instead uses known prior and disjoint pairs | Its particular observable calibration never has U<0; existing audited finding |
| New U_sep | Candidate product-norm upper term minus baseline Markov lower term | New fixed-model certificate and separate actual examples | Coverage1; strict acceptance1−2^-15; complete paid ratio79/2293760 |
| Existing scalar-range alternative | `Noff*r_a²/ell_a−r_0²/(4*Noff*ell0)` | Remains informal; not imported as a Lean result | Already accepts when both baseline values appear; severe dimension factor for partial removal |

The scalar-range alternative's existence was already known. No minimum of separately calibrated bounds is taken and no novelty claim is made.

`NegativeUAlgebra` proves the paired all-pairs identity and expectation Delta, using 16 independent base observations and **120 dependent pairs**. The primary-source audit in `LITERATURE_AND_POWER.md` maps the actual bounded-kernel/range and symmetrization hypotheses of Maurer–Pontil, Peel–Anthoine–Ralaivola and Nguyen. Their unmodified direct-contrast additive terms at 16 base observations already exceed the kernel width; these particular imports cannot give a negative endpoint. Hanson–Wright addresses degree-two quadratic forms and supplies an unspecified universal constant; it cannot be applied directly to the degree-four variance contrast or assigned a deployable constant without further work. These source-derived observations are not new Lean theorems.

## What remains open

- **OPEN:** measurable random-history lift and existing-procedure transport for this new endpoint. The old known-prior/disjoint-pair history theorem does not supply them.
- **OPEN:** useful quantitative power for broad nonzero-residual classes, beyond the explicit five-dimensional class and its strong geometry assumptions.
- **OPEN:** cheap valid rescue on the saved 48-matrix/3072-path development cohort. Its ideal headroom allows only1/2/4/4 fresh checks at q24/26/28/32, while the current norm-proof allowance needs at least8 for a feasible95% allocation. A sharper16-new-check endpoint alone cannot remove that obstruction. This bounds the proof allowance, not actual failure probability.
- **OPEN:** certified reuse of already paid information with a correct dependence argument, multiple/repeated/adaptively tuned comparisons, and their error accounting.
- **OPEN:** QR/oracle-program refinement, finite-precision stability, conservative rounding and runtime cost attribution. Exact-real proofs verify none of those execution details.
- **INFORMAL:** scalar-range alternative and the stronger exact power-class equality. Imported concentration formulas were audited for applicability but not formalized.

No new stochastic experiment, bootstrap, matrix-vector experiment or oracle query was performed. Existing proof modules, dependencies, reports, decks and experimental data are preserved; the actual protected-hash comparison is in `VALIDATION.json`.

## Audit and reproduction

`TARGET_FIDELITY.md` and the per-scope fidelity files were written before the corresponding proofs. `ASSUMPTION_REGISTER.json`, `DEPENDENCY_REGISTER.json`, `PUBLIC_SIGNATURES.txt` and `signatures-and-axioms.log` give exact scope and transitive dependencies. `AllNewProofsSkillAudit.lean` reproduces all new source in dependency order for the updated mathproof checker, with a source map proving which import lines were hoisted. `sources/` is a snapshot of the actual modules. `VALIDATION.json` gives actual exit codes and preservation results. The proof library's separate public import is `RandNLA.NegativeUConfidence`.

From the workspace root, run the existing virtual environment's Python on `results/negative_u_lean_20261021_v1/validate.py`. It builds the new public import and old matrix/history/core imports without updating dependencies; runs the bundled skill checker; prints every exact signature and transitive axiom set; scans the original sources; and verifies the protected inputs. `exact_arithmetic.py` separately checks the rational calibration and all17 count cases without random draws.

**Strongest checked statement:** the prior-free fixed-model confidence endpoint has quantified useful acceptance and a complete, fully charged fresh-final mean-MSE improvement for the explicit positive-residual class, in addition to the exact-removal example. The general-history and execution boundaries above remain open.
