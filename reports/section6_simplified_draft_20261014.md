# Proposed replacement for Section 6: Confidence bounds and their budget limits

**Adopted October 15, 2026.** This reviewed proposal has been integrated into the current manuscript, with numbered statements/proofs and consistent links to the revised Section 5 notation. The draft below is retained as the review snapshot; the manuscript's `sections/confidence.tex` is authoritative.

Prepared October 14, 2026. This is a review draft, separate from the current manuscript. It incorporates verified simplifications and explicitly identifies strengthened bounds. The original frozen constructions and their numerical records remain available in the project provenance.

## Fixed actions and the risk target

Condition on the information $\mathcal F$ available before certification. It fixes the candidate and baseline bases, their construction costs, and their positive final-probe counts. Let $s\ge2$ be the fixed integer number of certification queries. For action $x\in\{a,0\}$, write

\[
R_x=I-Q_xQ_x^\top,\qquad H_x=R_xAR_x,
\qquad X_{x,i}=g_i^\top H_xg_i.
\]

The certification probes are fresh independent coordinate-Rademacher vectors; each common probe is shared between the two actions. With the required basis products already cached and charged, each $g_i$ costs one new matrix-vector query.

The one-probe variance is $\sigma_x^2=\operatorname{Var}(X_{x,i}\mid\mathcal F)$, and the risk difference of interest is

\[
\Delta=\frac{\sigma_a^2}{\ell_a}-\frac{\sigma_0^2}{\ell_0}.
\]

Here $\ell_a=\ell_{\rm paid}=m-c_{\rm pre}-s$ includes the $s$ paid certification queries; $\ell_0=m-c_0$ describes the original baseline. The costs $c_{\rm pre}$ and $c_0$ are the candidate's total cost before certification and the original baseline's construction cost. All probabilities and moments in this section are conditional on $\mathcal F$. Final estimation uses a separate fresh batch.

## Exact variability and simultaneous variance bounds

For a single fixed action, suppress its index and write $\mu=\operatorname{tr}(H_x)$ and $\mu_4=\mathbb E(X_i-\mu)^4$. When $\sigma^2>0$, define actual kurtosis by $K=\mu_4/\sigma^4$. The exact sample-variance identity is

\[
\operatorname{Var}(\widehat\sigma_s^2)
=\frac{\sigma^4}{s}\left(K-1+\frac2{s-1}\right).
\]

The actual kurtoses of the two actions need not be equal. Appendix A's degree-two moment calculation proves $K\le15$ for each positive-variance residual quadratic form. If $\sigma^2=0$, the observation is constant and the sample variance is zero almost surely; no kurtosis ratio is defined.

For total failure probability $0<\delta_{\rm joint}<1$ across the two fixed actions, allocate $\delta_{\rm joint}/2$ to each. Chebyshev and a union bound give the common conservative relative radius

\[
\varepsilon
=\sqrt{\frac{2[14+2/(s-1)]}{s\delta_{\rm joint}}}.
\]

With probability at least $1-\delta_{\rm joint}$, both actions satisfy

\[
\sigma_x^2\ge\frac{\widehat\sigma_{x,s}^2}{1+\varepsilon},
\qquad
\sigma_x^2\le\frac{\widehat\sigma_{x,s}^2}{1-\varepsilon}
\quad\text{when }\varepsilon<1.
\]

At $s=32$ and $\delta_{\rm joint}=0.05$, this radius is approximately $4.19293$. It is larger for smaller $s$, so this conservative route does not provide the finite candidate variance upper bound needed for acceptance on that grid. The baseline lower bound remains valid. This does not establish that the exact kurtosis of every residual is large or that all confidence constructions fail.

The original recorded calculation used the valid but looser bound $K\le81$ and obtained radius approximately $10.00403$ at the same setting. That historical result remains valid; the sharper moment lemma improves its number without resolving the budget obstruction.

## A one-sided lemma, then its component application

For any unbiased scalar estimator $\widehat\theta$ of $\theta$ with finite variance, Cantelli's inequality states, for $t>0$,

\[
\Pr(\theta-\widehat\theta\ge t)
\le
\frac{\operatorname{Var}(\widehat\theta)}
{\operatorname{Var}(\widehat\theta)+t^2}.
\]

Equivalently, for $0<\delta<1$,

\[
\Pr\!\left(
\theta\le\widehat\theta+
\sqrt{\frac{1-\delta}{\delta}\operatorname{Var}(\widehat\theta)}
\right)\ge1-\delta.
\]

A proved variance upper bound can replace the variance in this radius. Zero variance gives a deterministic equality.

Apply the first form to the individual squared-deviation component. For a fixed action with $\sigma^2>0$, let

\[
V_i=\frac{(X_i-\mu)^2}{\sigma^2},\qquad
\bar V=\frac1s\sum_{i=1}^sV_i.
\]

Then $\mathbb EV_i=1$ and $\operatorname{Var}(\bar V)=(K-1)/s$. For $t>0$, the substituted result is

\[
\Pr(\bar V\le1-t)
\le\frac{K-1}{K-1+st^2}
\le\frac{14}{14+st^2}.
\]

For $0<t<1$ and $s\le32$, the last upper bound exceeds $7/23\approx0.304348$, so it cannot meet a failure target of $0.05$. This statement concerns the specified conservative bound, not the actual probability. At $K=1$, $V_i=1$ almost surely and the exact lower-tail probability is zero.

This calculation needs no truncation cutoff, bias estimate, structural ratio, or additional probability-bound function. It also does not control the complete sample variance, since

\[
\frac{\widehat\sigma_s^2}{\sigma^2}
=\frac{s}{s-1}
\left[\bar V-\frac{(\bar X-\mu)^2}{\sigma^2}\right].
\]

The subtracted sample-mean term still requires control. The normalization by $\mu,\sigma$ is for analysis, not an observable decision rule. The earlier truncation–Bernstein analysis can be retained in supporting material as a separate recorded route.

## A paired certificate under a valid norm prior

Take an even number $s\ge2$ of certification queries and form $s/2$ disjoint pairs. Define

\[
D_j=
\frac{(X_{a,2j-1}-X_{a,2j})^2}{2\ell_a}
-\frac{(X_{0,2j-1}-X_{0,2j})^2}{2\ell_0},
\qquad
\bar D=\frac2s\sum_{j=1}^{s/2}D_j.
\]

Each $D_j$ has expectation $\Delta$, and the pairs are conditionally iid. The two action contributions within a pair may be dependent. This disjoint-pair average differs from the all-pairs sample-variance difference in Section 5; both estimate the same risk difference.

The centered difference $D_j-\Delta$ has degree at most four in the signs, whereas each centered action observation has degree at most two. The degree-two bound $K\le15$ therefore cannot be applied to the kurtosis of $D_j-\Delta$. Its generic hypercontractive fourth-moment factor is 6561. The earlier data-only scale constructions and their stated budget limitations remain separate from the norm-prior certificate below, which uses the marginal moments of each action rather than a degree-two kurtosis bound for $D_j$.

Assume that a valid finite bound $\|H_0\|_F\le M_0$ is fixed before certification and that the candidate extends the baseline subspace, so $R_aR_0=R_a$. For $0<\delta<1$,

\[
\boxed{
\Pr\!\left(
\Delta\le\bar D+
8M_0^2\left(\frac1{\ell_a}+\frac1{\ell_0}\right)
\sqrt{\frac{1-\delta}{s\delta}}
\right)\ge1-\delta.
}
\]

To prove this, nesting gives $H_a=R_aH_0R_a$ and $\sigma_x^2\le2M_0^2$ for both actions. The variable $(X_1-X_2)^2/2$ is sample variance based on two observations. The exact sample-variance identity and $K\le15$ therefore give variance at most $8\sigma_x^4$. The triangle inequality for centered $L^2$ norms yields

\[
\operatorname{Var}(D_j)
\le8\left(\frac{\sigma_a^2}{\ell_a}+\frac{\sigma_0^2}{\ell_0}\right)^2
\le32M_0^4\left(\frac1{\ell_a}+\frac1{\ell_0}\right)^2.
\]

Averaging the $s/2$ independent pairs divides this variance by $s/2$. Substituting that bound into the one-sided lemma gives the displayed radius. Zero-variance action contributions are deterministic and need no kurtosis ratio; $M_0=0$ makes the result deterministic with radius zero.

The per-pair constant 32 improves the original valid constant 164 by using the appendix's sharper fourth-moment bound. It does not modify the frozen numerical evidence. Useful acceptance remains a separate question. Accepting only when the displayed upper bound is nonpositive controls the joint event of acceptance and a harmful candidate; it does not automatically control harm conditional on acceptance or make paid fallback as safe as the unstarted baseline. If the norm prior holds only with a stated probability, its failure allowance must be included. Any queries needed to obtain the prior must also be charged.
