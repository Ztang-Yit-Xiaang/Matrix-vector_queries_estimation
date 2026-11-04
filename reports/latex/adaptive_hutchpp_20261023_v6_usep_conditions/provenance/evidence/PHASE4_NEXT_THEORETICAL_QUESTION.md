# A precise next theoretical question

**Study relative risk-curve distortion under explicit delocalized orientation assumptions, rather than attempt a universal quarter-budget bound.** No new allocation theorem is proved in Phase4.

Let λ_i=η+(1−η)i^(−a), d finite, A=Udiag(λ)Uᵀ, U Haar orthogonal independent of coordinate-Rademacher S. For each fixed A define the rank-aware population curve

\[
R_{A,m}(q)=\mathbb E_S\frac{2\|\operatorname{off}(P_{A,S,q}AP_{A,S,q})\|_F^2}{m-q-r_{A,S,q}},
\]

over fixed widths that are feasible under the sketch law. For the positive full-rank spectra and budgets in this phase, the production domain is0≤q≤floor((m−1)/2), with the actual accepted rank retained on every path. Let b=floor(m/4). Define the ideal Haar-averaged top-eigenvector curve

\[
G_{\lambda,m}(q)=\frac{2}{m-2q}\frac{d\sum_{i>q}\lambda_i^2-(\sum_{i>q}\lambda_i)^2}{d+2},
\quad J_H=\frac{\min_{q\le b}G(q)}{\min_qG(q)}-1.
\]

This G is an exact calculation for a different, idealized projector model. It is not the actual R curve, a universal lower bound, or an online quantity.

## Proposed question, not an asserted theorem

Under what explicit conditions on(η,a,d,m), delocalization of U and randomized range capture can one control

\[
\Delta_{25}(A,m)-J_H(\lambda,m),
\]

or a one-sided envelope for this difference, with probability over U? In particular, can a positive margin below the surrogate5% boundary imply an actual5%-near-optimal capped allocation for most U? First seek a meaningful parameter-dependent error term; do not assume that the empirical5% threshold is exact.

The practical scope motivating the question is power exponents.5–2.5, floors0–.02, d512/2048 and m60–256, with discrete budgets and independent validation subsets documented in the report. Existing d8192 results are retrospective context, not a new Phase4 mechanism validation. The data do not establish a theorem on a continuous parameter box or an asymptotic limit.

The naive implication J_H≤.05⇒Δ25≤.05 is already empirically rejected: new a2.1,eta.0003,d512,m128 matrices under double-Walsh and Haar have J_H1.424% but refined losses6.159%/5.976%. An old discovery matrix even has J_H0 with a refined loss above5%. A future statement needs explicit range-capture/curve-distortion assumptions or an error allowance; changing the empirical threshold after seeing these cases would not constitute a validated theorem.

## What must be controlled

1. Actual subspace capture by AηS, including the contribution of ηS to the range, not only an ideal eigenvalue tail.
2. The coordinate diagonal correction, including D and the nonnegative PSD cross term C; a Frobenius-only bound may lose the mechanism.
3. The query denominator and rank-rejection events jointly with energy, rather than their separate means.
4. Relative curve shape near both the capped and unrestricted optima. Uniformly accurate absolute residual energies may be unnecessarily strong; an arbitrary multiplicative rescaling cancels from the cap ratio.
5. Orientation: coordinate-aligned examples have exact q0 MSE0 and must be excluded from any strictly positive-relative-risk statement by a transparent assumption.

The same-U deterministic controls make item4 concrete. In the new double-Walsh false-safe case, ideal deflation at q38 has2.35% higher risk than at q32, but the actual/ideal-fixed-U risk factor decreases4.156→3.825 (7.97%). The actual risk therefore decreases. Haar shows the same mechanism (factor4.137→3.880), while replacing the fixed-U ideal with the Haar-averaged ideal changes its cap excess only slightly. A future proof should control **variation of the range-basis distortion across relevant widths**, not merely bound its absolute size or assert that ideal eigenvectors describe actual capture. These factors are observed diagnostics, not a general lower-bound relation.

An elementary transfer observation illustrates the missing theoretical input. If positive curves happen to satisfy c(1−δ)G(q)≤R(q)≤c(1+δ)G(q), with c>0 and0≤δ<1, for all feasible q, then their cap ratios satisfy

\[
1+\Delta_{25}\le\frac{1+\delta}{1-\delta}(1+J_H).
\]

This follows immediately by comparing the two minima. It is **not** evidence that such a small δ holds for randomized range sketches, and does not prove a5% quarter cap. The research problem is to establish useful distortion or localized one-sided bounds under stated assumptions.

## Stop conditions for a future proof project

If independent false-safe cases prevent a useful small one-sided error bound, first analyze their capture/diagonal profiles rather than prove the wrong surrogate rule. Preserve the rank-one Rademacher miss counterexample from prior phases and coordinate-zero controls. No universal q*/m upper bound follows from positive eigenvalues, PSD, or this finite empirical grid.
