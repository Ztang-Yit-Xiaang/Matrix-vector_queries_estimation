# Notation and formula-readability diagnosis — October 14, 2026

**Implementation update — October 15, 2026.** The author approved these changes, and the current manuscript now applies the coherent notation revision together with the reviewed Chapter 6 simplification. The diagnosis below remains the record of the pre-revision report; its unchanged/pending statements refer to the October 14 audit. See the manuscript's `REVISION_20261015.md` and the dated notation revision record for current scope and validation.

## Verdict and scope

The author's criticism is supported by the current detailed manuscript. It contains unnecessary aliases, overloaded letters, omitted links between general and specialized notation, and proof expansions that introduce more symbols than the argument needs. The previous kurtosis checks addressed specific mathematical identities and confidence directions; they were not a complete notation/readability audit.

This diagnosis reads the authoritative [LaTeX manuscript](latex/adaptive_hutchpp_20260919/main.tex), including all ten section sources. Two independent read-only reviews covered notation and formula simplification. **The report sources and PDFs have not been changed in this audit.** The proposed formulas below are replacements to use in a coherent revision, not a claim that the existing report has already been rewritten.

## 1. Actual duplicate names and missing links

Line numbers refer to the current files under `latex/adaptive_hutchpp_20260919/`.

| Issue | Evidence | Diagnosis and proposed treatment |
| --- | --- | --- |
| Residual count renamed | `sections/allocation.tex:28`, `sections/experiments.tex:39`; compare `sections/preliminaries.tex:50` | $D=m-q-r$ is exactly the previously defined $\ell$. Use $\ell$ in the marginal result and its experimental discussion. |
| Dominant rank renamed | `sections/introduction.tex:21`, `sections/preliminaries.tex:29`, `sections/capture.tex:4` | $r_\star$ and $k$ represent the same dominant spectral rank. Use $k$ throughout. Retain $r$ for accepted rank; it is a different quantity. |
| Risk difference renamed | `sections/certification.tex:151`, `sections/confidence.tex:180`, `sections/discussion.tex:55` | $\Delta_R$ in Discussion is the same target already called $\Delta$. Use $\Delta$ consistently. |
| Candidate denominator changes without specialization | `sections/certification.tex:193–208`, `:222` | The general candidate risk uses $\ell_a$, but the acceptance rule uses $\ell_{\rm paid}$. State $\ell_a=\ell_{\rm paid}$ before specializing, or give the general rule with $\ell_a/\ell_0$ first. This affects the interpretation of the guarantee, not merely typography. |
| Residual matrices/projectors change indexing without a definition | `sections/preliminaries.tex:7`, `sections/certification.tex:7`, `sections/confidence.tex:88`, `:183` | Explicitly define $R_x:=R_{Q_x}$ and $H_x:=H_{Q_x}$. For a generic fixed residual, say which $H_x$ or $H_Q$ is denoted by $H$. These are legitimate specialized objects once the link is stated. |
| Risk changes from basis to allocation to action indexing | `sections/preliminaries.tex:139`, `sections/allocation.tex:13`, `sections/certification.tex:12` | The risk depends on both the basis and its final-probe count. State this dependence once, then explain the allocation specialization $Q_q$, $\ell_q=m-q-r_q$ and the action specialization $Q_x$, $\ell_x$. Avoid making the reader infer that these are the same risk family. |
| Sample-variance batch index silently suppressed | `sections/certification.tex:36`, `:146`, `:197` | Define the action-indexed sample variance with batch size $s$ once; explicitly suppress $s$ when the batch is fixed. The shorter form is then justified. |
| Generic mean never explicitly specialized | `sections/certification.tex:43` versus the residual trace identity | State $\mu_x=\operatorname{tr}(H_x)$ when applying the sample-variance lemma. |
| Pair count disconnected from query count | `sections/confidence.tex:183–186` | Say that $n$ disjoint pairs consume $2n$ certification queries; when all $s$ probes are paired, $s=2n$. If a leftover probe is unused, say $n=\lfloor s/2\rfloor$. Do not merge these counts. |
| Energy notation changes type | `sections/allocation.tex:28–31` | $E$ first means the function $E_G$ or $E_R$, then the same letter means its scalar value at $Q$. Fix the probe law and keep $E(Q)$ and $E(Q')$ in the reader-facing calculation, or explicitly introduce scalar values once without rebinding the function name. |

The general directed acceptance condition should read

\[
\widehat\sigma_a^2\le
\frac{1-\varepsilon_{a,-}}{1+\varepsilon_{0,+}}
\frac{\ell_a}{\ell_0}\widehat\sigma_0^2,
\qquad 0\le\varepsilon_{a,-}<1.
\]

Then identify $\ell_a=m-c_{\rm pre}-s$ for the paid candidate. The original baseline's $\ell_0=m-c_0$ and the paid fallback's final count must retain their distinct meanings.

## 2. Overloaded letters that make the argument harder to follow

- **$h$:** projected probe vectors in `preliminaries.tex:83` and `certification.tex:19`; a pair kernel and its projections $h_1,h_2$ in `certification.tex:81–88`; polynomial degree in `confidence.tex:29`. Use a local kernel family such as $\psi,\psi_1,\psi_2$ only in a general lemma, and display the application with those functions substituted out. Use a separate explicit degree symbol, such as $p$, in the hypercontractivity statement. Projected probes can retain their existing notation.
- **$D$:** remaining final-probe count, a probability-bound function $D_{s,\kappa}$, and paired observations $D_j$. Eliminate the count alias in favor of $\ell$; keep $D_j$ for paired observations. The truncation probability bound can be displayed directly or given a clearly probability-specific name if it is reused.
- **$T$:** the ideal spectral tail $T(j)$ and the unrelated truncation cutoff $T$. Use $\tau$ for the cutoff, retaining $T(j)$ for the spectral tail.
- **$E$:** an energy function/value and the simultaneous confidence event in `certification.tex:169`. Write the event $\mathcal E$.
- **Temporary $M,L$:** introduced only for the expanded moment proof in `certification.tex:94–122`. They can be removed by deriving the sample-variance moments directly from the decomposition below.

Not every reuse of a standard letter is a mathematical error. The practical problem here is the number of translations a reader must perform, especially across adjacent sections. Adding more aliases to the notation table would not adequately solve it.

## 3. U-statistic and Hoeffding passage: explain the general lemma first

For independent identically distributed observations, let $\psi$ be a symmetric square-integrable kernel. Let $X'$ be an independent observation with the same law. Define

\[
U_s=\frac{2}{s(s-1)}\sum_{1\le i<j\le s}\psi(X_i,X_j),
\qquad \theta=\mathbb E\psi(X,X'),
\]

\[
\psi_1(x)=\mathbb E\psi(x,X')-\theta,
\qquad
\psi_2(x,y)=\psi(x,y)-\theta-\psi_1(x)-\psi_1(y).
\]

Explain their roles in words: $\psi_1$ is the contribution of one observation after averaging over its partner; $\psi_2$ is the remaining pair interaction. The general decomposition is

\[
U_s-\theta
=\frac2s\sum_{i=1}^s\psi_1(X_i)
+\frac{2}{s(s-1)}\sum_{1\le i<j\le s}\psi_2(X_i,X_j),
\qquad
\mathbb E[\psi_2(X,X')\mid X]=0.
\]

This follows by substituting the kernel decomposition into the sum: each observation appears in exactly $s-1$ pairs. Keep this local notation inside the explanation of the general lemma and its immediate specialization.

## 4. Immediately show the substituted sample-variance result

For sample variance, $\psi(x,y)=(x-y)^2/2$, $\theta=\sigma^2$, and

\[
\psi_1(x)=\frac{(x-\mu)^2-\sigma^2}{2},
\qquad
\psi_2(x,y)=-(x-\mu)(y-\mu).
\]

The reader-facing identities should then contain the actual expressions:

\[
\widehat\sigma_s^2
=\frac{1}{s-1}\sum_{i=1}^s(X_i-\bar X)^2
=\frac{1}{s(s-1)}\sum_{1\le i<j\le s}(X_i-X_j)^2,
\]

\[
\boxed{
\widehat\sigma_s^2-\sigma^2
=\frac1s\sum_{i=1}^s\big[(X_i-\mu)^2-\sigma^2\big]
-\frac{2}{s(s-1)}\sum_{1\le i<j\le s}(X_i-\mu)(X_j-\mu).
}
\]

The first sum measures fluctuations in individual squared deviations. The second is the degenerate pair interaction: averaging over either partner gives zero. Only the second component is generally degenerate; simplifying the notation must preserve this fact.

**Normalization:** $\binom{s}{2}^{-1}=2/[s(s-1)]$ is correct. For the sample-variance kernel, the factor $1/2$ cancels that 2, giving $1/[s(s-1)]$ in the fully substituted pair formula. The reciprocal binomial is unnecessary in this application.

The confidence section should subsequently refer to the “first component” and “degenerate pairwise component,” or show their explicit formulas. It should not require readers to recall $h_1,h_2$ from several pages earlier.

## 5. A shorter proof of the exact moment identity

For the proof only, set $Z_i=X_i-\mu$. The two components in the boxed decomposition have mean zero and are uncorrelated by independence and centering. Their variances are

\[
\operatorname{Var}\!\left(\frac1s\sum_i(Z_i^2-\sigma^2)\right)
=\frac{\mu_4-\sigma^4}{s},
\]

\[
\operatorname{Var}\!\left(-\frac{2}{s(s-1)}\sum_{i<j}Z_iZ_j\right)
=\frac{2\sigma^4}{s(s-1)}.
\]

Distinct pair products are uncorrelated because a centered independent factor remains to its first power, even when the pairs share one index. The covariance between the two components also vanishes for the same reason. Adding the variances gives

\[
\operatorname{Var}(\widehat\sigma_s^2)
=\frac{\mu_4-\sigma^4}{s}+\frac{2\sigma^4}{s(s-1)}
=\frac{\sigma^4}{s}\left(K-1+\frac2{s-1}\right).
\]

This replaces the additional definitions of $M,L$ and three separate raw-sum moment expansions. It explains the two sources of sampling variability and preserves the exact equality. The iid/finite-fourth-moment assumptions and deterministic zero-variance branch remain essential. In the adaptive application all statements are conditional on the information freezing the action.

## 6. Other formulas that can be more direct

The marginal result can start from the two risks themselves:

\[
\mathcal R'-\mathcal R
=\frac{2E(Q')}{\ell-2}-\frac{2E(Q)}\ell,
\qquad
\mathcal R'<\mathcal R
\iff
\frac{E(Q)-E(Q')}{E(Q)}>\frac2\ell,
\]

for $\ell>2$ and $E(Q)>0$. This makes the two lost final probes visible. The current nested negative numerator and two boxed equivalent conditions are unnecessary for the main explanation. The fully expanded identity can remain in a proof if it serves a specific purpose; the zero-energy branch must remain explicit.

The structural-prior theorem can display its confidence radius directly:

\[
\Pr\!\left(
\Delta\le\bar D+
M_0^2\left(\frac1{\ell_a}+\frac1{\ell_0}\right)
\sqrt{\frac{164(1-\delta)}{n\delta}}
\right)\ge1-\delta,
\qquad \bar D=\frac1n\sum_{j=1}^n D_j.
\]

The variance envelope can remain in its proof, instead of being another symbol the theorem's reader must remember. Its pairwise variance calculation is the sample-variance identity at sample size two; refer to that result rather than repeat the fourth-power expansion. Preserve the known norm prior, nesting, freshness, positive denominators, and all probability/cost qualifications.

Use ordinary scalar fractions such as $1/\ell$, $1/(s-1)$, and $1/n$ for averages. This does not extend to replacing matrix inverses or inverse square roots by scalar division; those represent real operations. Remove duplicate displays of the same ideal marginal condition in the corollary statement and proof when a reference suffices.

## 7. Distinctions a consistent revision must retain

- $q$, $r$, and $k$: attempted sketch directions, accepted directions, and dominant spectral rank.
- $\ell$, $s$, and $n$: final estimation probes, certification probes, and disjoint probe pairs.
- $\mathcal F$ and $\mathcal G$: information before certification and information before final estimation.
- $T(r)$, $E_G(Q)$, and $E_R(Q)$: ideal spectral tail, realized Gaussian energy, and realized Rademacher energy.
- $\sigma_x^2$ and $\operatorname{Var}(D_j)$: variance of one residual observation and variance of one paired risk-difference observation.
- $\widehat\Delta$ from the full sample-variance difference and $\bar D$ from disjoint pairs: different statistics with the same target $\Delta$, not interchangeable estimators.
- Per-action failure probability and joint failure probability; actual moments and proved moment envelopes; original baseline and paid fallback.

The revision should use one symbol per fixed concept, give explicit specialization bridges, and present a general lemma followed immediately by its fully substituted application. It should not collapse distinct quantities merely to reduce the number of letters.

## Verification

The proposed pairwise sample-variance identity and substituted decomposition were checked exactly on 360 finite observation tuples at sample sizes 2–5. Four exact iid-distribution calculations check both component variances and zero covariance. These are algebra checks, not new research experiments or oracle queries. Source/PDF hashes and results are recorded in `notation_readability_audit_20261014_checks.json`. The independent reviews agree on the major aliases, coefficient normalization, shorter proof, and required distinctions. The report itself remains unchanged pending a coherent notation revision.
