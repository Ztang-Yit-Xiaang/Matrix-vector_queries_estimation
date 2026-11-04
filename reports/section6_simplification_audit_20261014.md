# Section 6: thorough notation and mathematical-simplification audit

**Implementation update — October 15, 2026.** The author approved the proposal, and its simplified arguments are now integrated into the current manuscript as revised T11–T13. The audit below remains the October 14 diagnosis. Earlier source/PDF preservation statements describe that read-only pass; current implementation checks are recorded separately in `Notation_Revision_20261015/` at the workspace root.

Date: October 14, 2026. Target: `reports/latex/adaptive_hutchpp_20260919/sections/confidence.tex`, titled **Confidence bounds and their budget limits**. This audit also checks the definitions in Sections 2 and 5 and the degree-two moment lemma in Appendix A.

## Verdict

Section 6 needs a coherent rewrite. It introduces several auxiliary quantities for an argument that can be made directly from the variance. The problem is not solved by shortening subscripts: simpler notation reveals that truncation is unnecessary for the particular lower tail under analysis. The existing appendix also supplies a tighter norm-prior certificate.

Three independent read-only reviews checked the component analysis, confidence calculation, and proposed mathematical improvements. The main report, its PDF, empirical records, and original confidence constructions remain unchanged during this audit. A concrete [replacement draft](section6_simplified_draft_20261014.md) is provided separately. New derivations below are elementary consequences of existing facts; no novelty or new empirical finding is claimed.

## 1. Notation and definition problems

| Current location | Problem | Treatment in the replacement draft |
| --- | --- | --- |
| Opening, lines 3–15 | The function signature $\varepsilon(s,\delta;K)$ adds a name to a locally fixed scalar. | State the batch/failure budget, then write $\varepsilon=\cdots$. |
| Lines 29–31 | $h$ is polynomial degree, although nearby sections use it for projected probes and U-statistic kernels. | State the degree-two and degree-four moment consequences directly. |
| Lines 36–77 | $\varepsilon_{\rm Ch}$ is another radius name; $\delta$ and $\delta_{\rm joint}$ concern different events. | Use one local radius name. Preserve the difference between one-action and joint coverage, or define the joint budget first and explicitly allocate half to each action. |
| Line 88 | Bare $H$ has no explicit connection to the previously defined $H_Q,H_x$. | Define $R_x=I-Q_xQ_x^\top$ and $H_x=R_xAR_x$ when introducing the action family. Suppress the action index only for an explicitly fixed action. |
| Lines 96–105 | $t,u,v,V,p_\kappa$ are introduced in succession before the target of the calculation becomes clear. | For the component argument, define only $V_i=(X_i-\mu)^2/\sigma^2$ and its average. State the probability to be bounded immediately. |
| Lines 108–160 | $T,a_T,\beta_\kappa,\nu_\kappa,x,D_{s,\kappa}$ form a long chain of intermediates; $T$ also denotes the spectral-tail function elsewhere and $D$ denotes other objects. | The direct one-sided argument below removes all these quantities from the main component analysis. Preserve the old truncation route in supporting/history material. |
| Lines 105,165 | References to $h_1,h_2$ require readers to recall functions from Section 5. | Refer to the explicit individual-deviation component and pairwise component; show the sample-mean correction when explaining what is still uncontrolled. |
| Lines 175–186 | $D_j$ and $\bar D$ estimate the same target as $\widehat\Delta$, but they are different statistics. | Keep distinct estimator names and say which pairs each estimator uses. |
| Lines 183–186 | $n$ pairs are not explicitly related to the charged $s$ queries. | For an even checking batch, write $s/2$ disjoint pairs and $\bar D=(2/s)\sum_{j=1}^{s/2}D_j$. No additional pair-count symbol is needed in the main theorem. |
| Lines 186–200 | $\bar v$ is introduced before the final confidence bound, making the reader substitute it mentally. | Display the final radius with its matrix-norm and budget factors already substituted. Keep any intermediate variance bound in the proof. |
| Lines 205–224 | The paired second-moment expansion and a separate generic Cantelli derivation repeat earlier work. | Recognize the pair kernel as sample variance at sample size two. State one general one-sided lemma, then apply it directly to both problems. |
| Throughout | Generic $K$ can look like a common exact kurtosis for both actions. | Explain that the action index is suppressed for a single law. Actual kurtoses can differ; the same proved numerical inequality applies to each. |

The necessary symbols remain: $s$ is certification queries, $\ell_x$ is final estimation queries, $\sigma_x^2$ is one residual-observation variance, $\Delta$ is the risk difference, and $M_0$ is a known valid norm prior. These quantities must not be merged. The pre-certification information $\mathcal F$ also retains its original meaning.

Likewise, degree-two action moments and degree-four signed-difference moments remain distinct. The bound $K\le15$ applies to a centered action observation, not to $D_j-\Delta$. The latter has generic fourth-moment factor 6561. The improved norm-prior bound below uses the action moments and the centered $L^2$ triangle inequality; it makes no degree-two kurtosis claim about the paired difference.

## 2. Exact algebraic cleanup of the existing truncation expression

On the original active domain $T\ge64$ and $0\le\beta<\varepsilon<1$,

\[
\min\{81,T^2/4,81-\max(0,1-\beta)^2\}
=81-(1-\beta)^2
=80+2\beta-\beta^2.
\]

The range term exceeds 81, and the third term never exceeds the first. Thus the three-way minimum obscures a simple expression. This is an exact rewrite under the stated domain, not a stronger variance bound. In particular, the fact that this envelope is at least 80 does not by itself justify using 80 as an upper bound.

If the original tail-bias calculation is retained, its two formulas can be written with one useful dimensionless intermediate:

\[
b=\frac{T}{4+4\sqrt{2T}\,\kappa},
\qquad
\beta=4T e^{-b}\frac{b+1}{b^2}.
\]

This follows from $b=a_T\sqrt T$. Rename the cutoff to $\tau$ if that historical calculation is presented beside the spectral tail $T(r)$.

## 3. Clipping gives a shorter variance proof

Let $V=(X-\mu)^2/\sigma^2$ for $\sigma^2>0$. Then

\[
\mathbb EV=1,\qquad \operatorname{Var}(V)=K-1.
\]

If clipping is retained, it cannot increase variance. For an independent copy $V'$,

\[
\begin{aligned}
\operatorname{Var}(\min(V,\tau))
&=\frac12\mathbb E\big[\min(V,\tau)-\min(V',\tau)\big]^2\\
&\le\frac12\mathbb E(V-V')^2
=\operatorname{Var}(V)=K-1.
\end{aligned}
\]

The inequality uses the 1-Lipschitz property of clipping. Therefore known $K\le81$ supplies variance envelope 80, and known $K\le15$ supplies envelope 14, for every $\tau>0$. This is a new elementary proof, stronger and simpler than the earlier mean-subtraction envelope. It needs neither the three-way minimum nor the condition $\tau\ge64$.

## 4. The lower-tail argument does not need clipping at all

For independent observations define $\bar V=s^{-1}\sum_iV_i$. We have

\[
\mathbb E\bar V=1,\qquad
\operatorname{Var}(\bar V)=\frac{K-1}{s}.
\]

Cantelli's one-sided variance inequality immediately gives, for $\varepsilon>0$,

\[
\boxed{
\Pr(\bar V\le1-\varepsilon)
\le\frac{K-1}{K-1+s\varepsilon^2}
\le\frac{14}{14+s\varepsilon^2}.
}
\]

The final inequality uses the appendix's proved degree-two bound $K\le15$, not an empirical kurtosis estimate. At $K=1$, $V=1$ almost surely and the event has probability zero; the exact fraction is zero and its denominator is positive.

For the range of relative deviations needed by the candidate upper-bound inversion,

\[
0<\varepsilon<1,\quad 1\le s\le32
\quad\Longrightarrow\quad
\frac{14}{14+s\varepsilon^2}
>\frac{14}{14+s}
\ge\frac7{23}\approx0.304348>0.05.
\]

Thus this specified conservative one-sided bound is still too weak for the declared confidence target, even after using the sharper fourth-moment result. This proves a limitation of that computed bound, not a lower bound on the actual failure probability or a universal impossibility theorem.

The same direct argument is also possible with one-sided Bernstein: $1-V\le1$, so no upper bound on $V$ is needed. Using variance envelope 14 gives

\[
\Pr(\bar V\le1-\varepsilon)
\le\exp\!\left[-\frac{s\varepsilon^2}{2(14+\varepsilon/3)}\right].
\]

Its specified upper bound exceeds $\exp[-32/(2(14+1/3))]\approx0.327496$ on the same grid. Cantelli is the simpler exposition here and is already needed for the paired certificate.

These statements concern only the individual squared-deviation component. They do not control the complete sample variance. The exact relation makes the missing correction visible:

\[
\frac{\widehat\sigma_s^2}{\sigma^2}
=\frac{s}{s-1}
\left[\bar V-\frac{(\bar X-\mu)^2}{\sigma^2}\right].
\]

A lower bound on $\bar V$ alone cannot control the subtracted sample-mean term. The quantities $\mu,\sigma$ in this normalization are for analysis; this expression is not offered as an observable decision statistic.

## 5. The existing appendix sharpens the norm-prior certificate

For one disjoint pair, let $W=(X_1-X_2)^2/2$. This is precisely sample variance at sample size two, so the existing exact identity yields

\[
\operatorname{Var}(W)=\frac{K+1}{2}\sigma^4\le8\sigma^4
\]

using $K\le15$. The original 81-based proof gave $41\sigma^4$.

Under the original supplied prior and nesting assumptions,

\[
\sigma_x^2\le2M_0^2,\qquad
\operatorname{Var}(D_j)
\le8\left(\frac{\sigma_a^2}{\ell_a}+\frac{\sigma_0^2}{\ell_0}\right)^2
\le32M_0^4\left(\frac1{\ell_a}+\frac1{\ell_0}\right)^2.
\]

The first inequality for the difference is the triangle inequality for centered $L^2$ norms. It permits arbitrary dependence between actions within each common-probe pair. Independence is required across the disjoint pairs.

With an even certification batch of $s$ queries, there are $s/2$ pairs. Therefore

\[
\bar D=\frac2s\sum_{j=1}^{s/2}D_j,
\qquad
\operatorname{Var}(\bar D)
\le\frac{64M_0^4}{s}
\left(\frac1{\ell_a}+\frac1{\ell_0}\right)^2.
\]

The same one-sided lemma supplies the completely substituted bound

\[
\boxed{
\Pr\!\left(
\Delta\le\bar D+
8M_0^2\left(\frac1{\ell_a}+\frac1{\ell_0}\right)
\sqrt{\frac{1-\delta}{s\delta}}
\;\middle|\;\mathcal F
\right)\ge1-\delta.
}
\]

This removes $n$ and $\bar v$ from the reader-facing theorem. The change from 164 to 32 in the per-pair variance envelope is a proved strengthening using an existing lemma, not a notation-only substitution. The original 164 result remains valid and its numerical records should remain historical. Neither version proves practical acceptance or paid-fallback safety. The zero-variance branches need no kurtosis ratio; $M_0=0$ is deterministic. A probabilistic norm prior needs its own failure allowance, and obtaining a prior consumes queries if it requires oracle access.

## 6. Proposed organization and notation policy

1. Define the fixed actions and their risk target once, linking $R_x,H_x,\ell_x$ to the previous section.
2. Give exact sample-variance variability, then the clearly allocated simultaneous confidence calculation.
3. State one one-sided variance lemma and reuse it for the simple component calculation and the paired certificate.
4. Present the component argument without truncation auxiliaries, and explicitly show why it is not a full-sample-variance certificate.
5. Give the paired estimator in the actual query count $s$, then substitute the variance bound into the final radius.
6. Retain the old truncation family and original constants in supporting/history material with an explicit distinction between the recorded route and the improved derivation.

The accompanying draft follows this order. Its clean notation is not achieved by silently identifying different quantities: original and paid denominators, pointwise and simultaneous probabilities, full-pair and disjoint-pair estimators, and pre-certification versus final-estimation information remain distinct.

## 7. Verification and remaining scope

Independent mathematical review checked the direct one-sided argument and the strengthened paired certificate. A further readback of both documents restored the degree-four scale caveat, made $s\ge2$ explicit, and added the bridge $\ell_a=\ell_{\rm paid}$. The draft reuses the generic lemma's deviation $t$ for its component application, leaving $\varepsilon$ as the computed simultaneous relative radius.

Exact finite-law checks cover 240 Cantelli cases, 20 clipping-variance cases, 360 pointwise sample-mean correction identities, 12 action-moment/two-observation variance cases, and 18 common-probe paired envelopes. The matrix examples include nontrivial nested projectors, a deterministic baseline with a variable candidate, and a zero norm prior. Another 20 exact checks verify the active-domain envelope reduction; 16 numerical checks verify the bias reparameterization and 108 verify the query-count forms of the final radius. These checks supplement the algebraic proofs rather than establishing universal results by numerical examples.

All 13 authoritative manuscript-source/PDF files match the hashes recorded before the earlier notation audit. No manuscript, PDF, empirical result, algorithm, oracle query, or bootstrap was changed. Detailed results and preservation hashes are in [the checks record](section6_simplification_audit_20261014_checks.json). The replacement remains a review draft; integrating its changed mathematical presentation would also require updating theorem references and the dependent teaching materials without rewriting historical experiments.
