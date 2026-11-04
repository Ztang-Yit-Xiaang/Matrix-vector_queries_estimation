# Query cost and the MSE trade-off

**Verdict: exact accounting and marginal identities are valid with the stated denominators.** Residual energy alone is not the objective. The identities below are already represented by the current manuscript's construction accounting, exact-risk theorem and Proposition3.1; this phase uses them to interpret completed offline curves.

## Assumptions and target

The matrix is fixed and real symmetric. Attempting q range columns costs q products. An accepted orthonormal basis of rank r_q≤q costs another r_q products for AQ. With fresh independent coordinate-Rademacher final probes,

\[
\ell_q=m-q-r_q>0,\qquad
R(q\mid Q_q)=\frac{2E_R(Q_q)}{\ell_q}.
\]

The fixed-matrix target is R̄_m(q)=E_S[2E_R(Q_q)/(m−q−r_q)], followed by minimization over fixed feasible widths. It is not the mean of pathwise optimal risks. Extra products used to evaluate a complete offline risk curve are recorded outside the production estimator ledger.

## What an additional attempted direction must buy

On a coupled nested path let the new accepted rank increase by Δr∈{0,1}. Its production cost is1+Δr and ℓ'=ℓ−1−Δr. Provided ℓ'>0 and E=E_R(Q)>0,

\[
R'<R\quad\Longleftrightarrow\quad
\frac{E-E'}{E}>\frac{1+\Delta r}{\ell}.
\]

An accepted direction costs two residual samples and must reduce energy by more than2/ℓ. A rejected direction with unchanged projector has E'=E, costs one sample and changes risk by

\[
R'-R=\frac{2E}{\ell(\ell-1)}\ge0.
\]

If E=0, no nonnegative risk strictly improves it; ratios are undefined and must not be manufactured with an absolute floor. A rejected direction remains zero. An accepted direction may create positive Rademacher energy, as the identity control shows.

The criterion is pathwise, not a statement that the fraction of improved paths is the correct objective. Expected MSE can improve even when fewer than half of paths improve, or worsen despite a majority of small improvements.

## Comparing mean curves when ranks are deterministic

If r_q=q on every outcome under the specified model, write e_q=E_S E_R(Q_q). For q₂>q₁ with positive e_(q₁), and m>2q₂,

\[
\frac{\bar R_m(q_2)}{\bar R_m(q_1)}
=\frac{e_{q_2}}{e_{q_1}}
 \frac{m-2q_1}{m-2q_2}.
\]

Thus the larger width helps exactly when e_(q₂)/e_(q₁)<(m−2q₂)/(m−2q₁). The first factor measures an energy change; the second is the probe-capacity penalty. Even a genuine energy decrease need not pay for the lost probes. For accepted-rank q→q+1 at m160,q15, the drop must exceed2/130≈1.53846%, matching the manuscript example.

This simplification is also an exact algebraic description of a completed finite sample whose ranks all equal q, using sample means in place of e_q. That observed full-rank property is not a claim that every possible Rademacher sketch has full rank. If rank is random, evaluate the per-path denominator first; in general

\[
\mathbb E\frac{2E_q}{m-q-r_q}
\ne\frac{2\mathbb E E_q}{m-q-\mathbb E r_q}.
\]

Rank and energy can be dependent, and replacing either by its mean can alter comparisons. The production implementation always retains the actual denominator even where a finite sample permits a convenient factorization.

For any paired path coupling with positive ℓ₁,ℓ₂, a rank-aware decomposition remains exact without deterministic-rank assumptions:

\[
\boxed{\bar R_2-\bar R_1
=\mathbb E\!\left[\frac{2(E_2-E_1)}{\ell_2}\right]
+\mathbb E\!\left[2E_1\!\left(\frac1{\ell_2}-\frac1{\ell_1}\right)\right].}
\]

The first term values the energy change at the new probe capacity; the second values the probe-capacity change at the old energy. It follows by adding and subtracting2E₁/ℓ₂ on each path and then averaging. For nested larger-q candidates with nondecreasing accepted rank, ℓ₂≤ℓ₁ and the second term is nonnegative. Otherwise its sign must be checked. The attribution is order-dependent: valuing the energy change at ℓ₁ and the capacity change at E₂ gives another exact split. These are descriptive allocations of the same total difference, not a unique causal effect or a new estimator.

## Floor-component risk reconstruction

Using the unscaled B and the D,T,C definitions in `MSE_DECOMPOSITION.md`, the exact conditional risk is

\[
R_\eta(q\mid Q)=\frac{2}{m-q-r}
\{\eta^2D+(1-\eta)^2T+2\eta(1-\eta)C\}.
\]

Average these already weighted terms over sketches to obtain an additive expected-MSE decomposition. Do not divide average components by an average rank-dependent denominator. For this PSD family all three contributions are nonnegative, but their relative shares change with η, q, orientation and the actual basis.

At the same attempted width and a predeclared reference η₀, the total matched-path risk difference has the exact split

\[
R_\eta(Q_\eta)-R_{\eta_0}(Q_{\eta_0})
=\underbrace{R_\eta(Q_{\eta_0})-R_{\eta_0}(Q_{\eta_0})}_{\text{direct coefficient effect}}
+\underbrace{R_\eta(Q_\eta)-R_\eta(Q_{\eta_0})}_{\text{basis/rank effect}}.
\]

Each counterfactual uses the rank of the basis at which it is evaluated. Consequently the basis/rank term includes a denominator change when accepted ranks differ. Both counterfactuals must remain feasible. Average paired path differences to retain their covariance. The two predeclared references0 and.005 can allocate different shares; this is reference dependence, not a contradiction.

If q is also reoptimized, all three effects are needed. Let q₀ be the width selected from the reference mean curve and q_η the target width. With the attempt width shown explicitly in the risk notation,

\[
\begin{aligned}
&R_\eta(q_\eta,Q_{\eta,q_\eta})-R_{\eta_0}(q_0,Q_{\eta_0,q_0})\\
={}&[R_\eta(q_0,Q_{\eta_0,q_0})-R_{\eta_0}(q_0,Q_{\eta_0,q_0})]\\
&+[R_\eta(q_0,Q_{\eta,q_0})-R_\eta(q_0,Q_{\eta_0,q_0})]\\
&+[R_\eta(q_\eta,Q_{\eta,q_\eta})-R_\eta(q_0,Q_{\eta,q_0})].
\end{aligned}
\]

These are the direct coefficient effect at q₀, the basis/rank effect at q₀, and the allocation effect on the target matrix. Every term retains its own basis rank and probe denominator. The selected widths are fixed across sketch paths by the relevant mean curves, rather than reselected pathwise. The same identity holds after paired averaging. With a sample-optimized target width, its averaged allocation term is nonpositive on that sample, not necessarily on independent paths. A direct/basis decomposition at a fixed q does not by itself explain a change in q* or a capped-oracle excess. Report actual MSE estimates, selected widths and ℓ values with all components.

## Why no allocation law follows yet

The pure-identity example has zero q0 risk and positive deflated risk for generic noncoordinate bases. A nonflat component can benefit from sketching. Their balance includes both the exact coordinate-dependent residual and the increasing probe penalty. PSD positivity of C, a large or small Frobenius tail, a floor-crossover index or a stable rank alone does not prove a quarter cap. Ideal spectral/Haar proxies are explanatory candidates, not substitutions for the observed expected-MSE target.

All comparisons in this phase remain offline. No selection probes, certification budget, adaptive controller or new trace estimator are introduced. Existing manuscript certification costs stay conceptually separate from this fixed-production-budget investigation.
