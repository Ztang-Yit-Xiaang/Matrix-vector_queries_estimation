# Exact spectral-floor decomposition and its scope

**Verdict: valid under the stated fixed-basis assumptions.** The cross term is nonnegative for the PSD component used in these experiments. It can be negative for a general symmetric component. These are finite-dimensional algebraic identities, not a Hutch++ allocation bound or a statement of monotonicity across matrices.

## Assumptions and notation

Let Q∈R^(d×r) have orthonormal columns, including the empty basis. Write W=QQᵀ, P=I−W, h_i=W_ii, and off(M)=M−diag(diag M). Then0≤h_i≤1, Σh_i=r, P²=P and Pᵀ=P. Let B be real symmetric, K=PBP, and

\[
D=\|\operatorname{off}(P)\|_F^2,\qquad
T=\|\operatorname{off}(K)\|_F^2,\qquad
C=\langle\operatorname{off}(P),\operatorname{off}(K)\rangle_F.
\]

The normalized power family in this phase is A_η=ηI+(1−η)B, with0≤η≤1 and B=U diag(i^(−a))Uᵀ. In particular0≼B≼I. Definitions in this note always use the unscaled B; multiplying C or T by(1−η) again inside their definitions would double-count the scaling.

## Decomposition

Linearity gives PA_ηP=ηP+(1−η)K. Expanding its squared off-diagonal norm gives the exact identity

\[
\boxed{E_\eta(Q)=\eta^2D+(1-\eta)^2T+2\eta(1-\eta)C.}
\]

For the alternative notation A=ηI+B̃, use E=η²D+T̃+2ηC̃ instead. Here B̃=(1−η)B, so T̃=(1−η)²T and C̃=(1−η)C. Both conventions are valid, but must not be mixed.

Because W is an orthogonal projector,

\[
D=\|W\|_F^2-\sum_i h_i^2
=r-\sum_i h_i^2=\sum_i h_i(1-h_i).
\]

Consequently0≤D≤r(1−r/d). The upper bound follows from Σh_i²≥r²/d. D=0 exactly when every h_i is0 or1, equivalently W is a coordinate projector. Thus D measures coordinate leakage of the accepted subspace, not just its rank.

## Cross-term sign: the PSD qualification matters

The key cancellation uses PK=K, not a generic claim about products of PSD matrices:

\[
\begin{aligned}
C&=\operatorname{tr}(PK)-\sum_iP_{ii}K_{ii}\\
 &=\operatorname{tr}(K)-\sum_i(1-h_i)K_{ii}
 =\boxed{\sum_i h_iK_{ii}}.
\end{aligned}
\]

If B≽0, then K≽0 and K_ii≥0, so **C≥0**. If additionally0≼B≼LI, then K≼LP and

\[
0\le C\le L\sum_i h_i(1-h_i)=LD.
\]

For the normalized power family L=1, giving0≤C≤D. Independently, Cauchy–Schwarz gives C²≤DT for every symmetric B, including signed controls. This inequality does not imply T≤C or T≤D.

The unqualified statement “the cross term need not be nonnegative” is correct for symmetric B but not for this PSD B family. For example B=−I gives K=−P and C=−D. At η=1/2, A_η=0 and the three signed terms cancel exactly. Enforcing C≥0 on such a signed control would be a mathematical error. PSD of A_η alone also does not suffice if B is indefinite: take B=diag(−1,1), η=1/2 and Q=(1,2)ᵀ/√5. Then A_η=diag(0,1) is PSD but C=−24/125.

## Convexity does not imply monotonicity

At a fixed Q,

\[
E_\eta=T+2\eta(C-T)+\eta^2(D+T-2C),\qquad
D+T-2C=\|\operatorname{off}(P-K)\|_F^2\ge0.
\]

This is a convex quadratic. If the quadratic coefficient is positive, its unconstrained minimizer is( T−C )/( D+T−2C ), clipped to[0,1] when optimizing on that interval. If the coefficient is zero then off(P)=off(K), and E_η is constant. Neither case implies a monotone response in η.

A concrete PSD example makes the distinction checkable. In d=3 take Q=(1,1,0)ᵀ/√2 and b=(−1/2,1/2,1/√2)ᵀ, with B=bbᵀ. Then D=1/2, T=5/8, C=1/4, and

\[
E_\eta=5/8-(3/4)\eta+(5/8)\eta^2.
\]

It decreases to E_(3/5)=2/5 and then increases to E_1=1/2. Replacing B by .1I+.9bbᵀ gives a positive-definite, norm-one example with the same interior minimum at η=5/9 after the affine parameter change. These examples establish nonmonotonicity under the general PSD assumptions; they do not assert a particular power-spectrum curve.

For actual sketch experiments Q=Q_(η,S) and accepted rank can depend on η. The fixed-Q quadratic does not control these basis changes. A matched-sketch comparison at the same q must separately report the direct coefficient effect at Q_ref and the target-basis effect. If comparing reoptimized q values, there is an additional allocation effect. Reference floors0 and.005 are predeclared; different references need not assign the same shares.

## Identity and orientation controls

For A=I, E_R(Q)=D. At q=0 the Rademacher trace estimate is exact. After one accepted Rademacher sketch column in dimension d>1, h_i=1/d and D=1−1/d>0, so the conditional MSE is2(1−1/d)/(m−2). Deflation has created off-diagonal risk while reducing Frobenius energy. A coordinate basis has D=0 and does not create this identity risk. This phenomenon already appears in the current manuscript's I₂ example after Proposition3.1; the present decomposition organizes its role in the floor experiments rather than claiming it as a new discovery.

## Ideal-Haar diagnostic, derived rather than assumed

This paragraph concerns an **ideal top-q eigenvector deflation model**. It does not describe the actual randomized range basis. Let U be Haar orthogonal and H=U diag(0_q,λ_(q+1),…,λ_d)Uᵀ. For d≥2 and a uniform unit vector x, sign symmetry eliminates odd moments. Rotation invariance of x₁ and(x₁+x₂)/√2 gives E x₁⁴=3E x₁²x₂². Expanding(Σx_i²)²=1 then yields

\[
\mathbb E x_i^4=\frac3{d(d+2)},\qquad
\mathbb E x_i^2x_j^2=\frac1{d(d+2)}\quad(i\ne j).
\]

Put s₁=Σ_(i>q)λ_i and s₂=Σ_(i>q)λ_i². Applying those moments to each row of U and summing diagonal squares gives

\[
\mathbb E_U\|\operatorname{diag}(H)\|_2^2
=\frac{s_1^2+2s_2}{d+2},\qquad
\boxed{\mathbb E_U E_R(H)=\frac{ds_2-s_1^2}{d+2}.}
\]

No independence between rows is required. Therefore F(q)=s₂−s₁²/d has the same relative ideal-Haar risk curve after division by m−2q, since the omitted factor d/(d+2) is independent of q. For numerical stability F can be evaluated as Σ_(i>q)(λ_i−μ)²+qμ² with μ=s₁/d. A zero reference must still be handled explicitly.

For d=1, every residual is diagonal and both sides of the energy formula are zero by direct evaluation; the two-coordinate moment derivation is unnecessary.

The component features follow from the same row moments. For the base spectrum β_i and the ideal projector onto the first q eigenvectors, let b₁=Σ_(i>q)β_i and b₂=Σ_(i>q)β_i². Then

\[
\mathbb E_U D=\frac{q(d-q)}{d+2},\qquad
\mathbb E_U C=\frac{q b_1}{d+2},\qquad
\mathbb E_U T=\frac{d b_2-b_1^2}{d+2}.
\]

Indeed, Σ_i E h_i²=q(q+2)/(d+2) gives D. The mixed sum Σ_i E h_i K_ii has q disjoint head/tail index pairs for each tail eigenvalue, so the mixed fourth moment gives C. The previous residual formula gives T. Ratios formed from these expected components are ratios of means; they are not expectations of pathwise component shares. These formulas are exact only in this ideal Haar model.

This is an offline ideal-Haar **feature**, not an equality for Hutch++ range sketches, not an equality for double-Walsh orientations, and not a proved lower bound for coordinate-Rademacher risk. For a flat identity spectrum it correctly gives zero at q0 and positive leakage q(d−q)/(d+2) after ideal Haar deflation, unlike a raw Frobenius-tail proxy.

## Numerical audit boundary

The identities assume exact orthonormality. For numerical Q, h can exceed1 only within a quantified orthogonality/row-dot error envelope; substantial violations must fail. The expressions r−Σh², Σh(1−h) and direct off-diagonal QQᵀ energy differ by trace orthogonality errors. Near coordinate/zero cases require verified direct or squared-factor evaluation, not unconditional clipping. Stable PSD diagonal evaluation uses K_ii=||sqrt(B)P e_i||². Main risks retain the preserved evaluator's cancellation diagnostics and fallbacks. Automated checks are saved under `audit/`; numerical examples support implementation fidelity, not universal claims.
