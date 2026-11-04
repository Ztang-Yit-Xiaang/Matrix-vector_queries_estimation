# Sample-variance confidence: current proof and preserved routes

**Current exposition, October 15, 2026.** This active note uses the manuscript's notation: $\mathcal F$ freezes actions before certification, $\mathcal G$ fixes the chosen action before final estimation, $\ell$ counts final probes, $s$ counts certification queries, and $K$ is actual kurtosis. Historical local theorem numbers 18–19 correspond to manuscript T7 and T11. The original frozen 81/truncation records remain below as provenance.

The conditional risk is a function of **both** the basis and the final count: $\mathcal R_G(Q,\ell)=2E_G(Q)/\ell$ and $\mathcal R_R(Q,\ell)=2E_R(Q)/\ell$. After fixing the final-probe law, suppress its subscript and write $\mathcal R(Q,\ell)$. At construction width $q$, the allocation specialization is $\mathcal R(q):=\mathcal R(Q_q,\ell_q)$, with accepted rank $r_q$ and $\ell_q=m-q-r_q$ before any extra checking charge. For certification action $x$, put $R_x:=R_{Q_x}$, $H_x:=H_{Q_x}$ and $\mathcal R_x:=\mathcal R_R(Q_x,\ell_x)=\sigma_x^2/\ell_x$. The paid specialization uses $\ell_a=m-c_{\rm pre}-s$, while the original baseline uses $\ell_0=m-c_0$; actual committed costs replace the simple construction ledger when checking is included.

## 1. Frozen-action assumptions

Let $A$ be symmetric, $Q_x$ have orthonormal columns, and $R_x=I-Q_xQ_x^\top$, $H_x=R_xAR_x$ for $x\in\{a,0\}$. Conditional on $\mathcal F$, the actions, paid costs and positive final counts are fixed. Fresh certification probes $g_i$ are iid coordinate-Rademacher, independent of $\mathcal F$, and shared between actions. Define

\[
X_{x,i}=g_i^\top H_xg_i,\quad \mu_x=\operatorname{tr}(H_x),\quad
\sigma_x^2=\operatorname{Var}(X_{x,i}\mid\mathcal F).
\]

All moments below are conditional on $\mathcal F$. The unbiased sample variance is $\widehat\sigma_{x,s}^2=\sum_i(X_{x,i}-\bar X_x)^2/(s-1)$, with $s\ge2$. A fixed action index is suppressed in a single-action lemma. Final estimator probes are a separate fresh batch.

## 2. Exact sample-variance identity (T7; legacy Theorem 18)

### A general pair-average lemma

Let $X$ and $X'$ be independent observations with the common law of the iid sample, and let $\psi$ be a symmetric square-integrable kernel. Set

\[
U_s=\frac{2}{s(s-1)}\sum_{i<j}\psi(X_i,X_j),\qquad
\theta=\mathbb E\psi(X,X'),
\]
\[
\psi_1(x)=\mathbb E\psi(x,X')-\theta,\qquad
\psi_2(x,y)=\psi(x,y)-\theta-\psi_1(x)-\psi_1(y).
\]

The first function measures one observation's contribution after averaging its partner; the second is the remaining pair interaction. Substitution into the pair sum gives

\[
U_s-\theta=\frac2s\sum_i\psi_1(X_i)
+\frac{2}{s(s-1)}\sum_{i<j}\psi_2(X_i,X_j),
\qquad \mathbb E[\psi_2(X,X')\mid X]=0.
\]

Each observation appears in exactly $s-1$ pairs, which explains the first coefficient. The zero conditional mean of the second function is called degeneracy. The notation $\psi_1,\psi_2$ is local to this general lemma.

### Substitute the sample-variance kernel

For $\psi(x,y)=(x-y)^2/2$, $\theta=\sigma^2$. Direct expectation and subtraction give $\psi_1(x)=[(x-\mu)^2-\sigma^2]/2$ and $\psi_2(x,y)=-(x-\mu)(y-\mu)$. The complete application therefore reads

\[
\widehat\sigma_s^2
=\frac1{s-1}\sum_i(X_i-\bar X)^2
=\frac1{s(s-1)}\sum_{i<j}(X_i-X_j)^2,
\]
\[
\boxed{\widehat\sigma_s^2-\sigma^2
=\frac1s\sum_i[(X_i-\mu)^2-\sigma^2]
-\frac{2}{s(s-1)}\sum_{i<j}(X_i-\mu)(X_j-\mu).}
\]

The first component measures fluctuations in individual squared deviations. The second is the degenerate pair interaction. The first need not vanish: only for special laws such as $X=\mu\pm\sigma$ is its squared deviation constant. The pair formula follows also from $\sum_{i<j}(X_i-X_j)^2=s\sum_i(X_i-\bar X)^2$. The factor one-half in the kernel cancels the 2 in the general pair average. Overlapping pair terms are not independent.

### Short proof of the exact moments

For this proof only, write $Z_i=X_i-\mu$. Both components in the boxed formula have mean zero, proving $\mathbb E\widehat\sigma_s^2=\sigma^2$. Independence and centering give

\[
\operatorname{Var}\!\left(\frac1s\sum_i(Z_i^2-\sigma^2)\right)
=\frac{\mu_4-\sigma^4}{s},\qquad
\operatorname{Var}\!\left(-\frac{2}{s(s-1)}\sum_{i<j}Z_iZ_j\right)
=\frac{2\sigma^4}{s(s-1)}.
\]

Distinct pair products are uncorrelated, including when they share an index: at least one independent centered factor remains to the first power. The covariance of the two displayed components vanishes for the same reason. Adding the variances proves

\[
\operatorname{Var}(\widehat\sigma_s^2)
=\frac{\mu_4-\sigma^4}{s}+\frac{2\sigma^4}{s(s-1)}
=\frac{\sigma^4}{s}\left(K-1+\frac2{s-1}\right),
\qquad K=\frac{\mu_4}{\sigma^4}\quad(\sigma^2>0).
\]

If $\sigma^2=0$, $X=\mu$ almost surely and every sample variance is zero; leave $K$ undefined. All these statements are conditional when the action is frozen before iid fresh probes. In the residual application, $\mu=\operatorname{tr}(H_x)$. An unknown actual $K$ leaves a parameterized identity; an empirical kurtosis estimate alone is not a proved confidence bound.

## 3. Known quadratic-chaos moment bounds

For $Z=g^\top H_xg-\operatorname{tr}(H_x)=g^\top Cg$, with $C=H_x-\operatorname{diag}(H_x)$, the centered polynomial has degree two. Generic hypercontractivity gives $\mathbb EZ^4\le81\sigma^4$. The manuscript appendix's corrected fourth-moment calculation sharpens this to $\mathbb EZ^4\le15\sigma^4$. For positive variance these are inequalities $K\le81$ and $K\le15$, not equalities; zero variance is handled directly.

The centered signed-pair difference has degree at most four and its generic fourth-moment factor is 6561. The degree-two bounds cannot be substituted for that different variable.

## 4. Simultaneous Chebyshev bound (T11; legacy Theorem 19)

For total failure allowance $0<\delta_{\rm joint}<1$, allocate $\delta_{\rm joint}/2$ to each action. The exact moment identity, the proved $K\le15$ and a union bound give

\[
\varepsilon=\sqrt{\frac{2[14+2/(s-1)]}{s\delta_{\rm joint}}}.
\]

With probability at least $1-\delta_{\rm joint}$, both sample variances differ from their true variances by at most $\varepsilon\sigma_x^2$. The radius decreases with $s>1$ because both $14/s$ and $2/[s(s-1)]$ decrease. At $s=32$, $\delta_{\rm joint}=0.05$, it is approximately $4.192928>1$; all smaller counts also fail the below-one requirement. This is vacuity of this conservative route, not universal impossibility.

The valid baseline lower bound is $\sigma_0^2\ge\widehat\sigma_{0,s}^2/(1+\varepsilon)$. A finite candidate upper bound through the same inversion requires $\varepsilon<1$. The older frozen $K\le81$ calculation gives radius $10.00403$ and remains valid as historical evidence. With actual known $K$, a single-action radius at $s=32$, $\delta=0.05$ is below one exactly when $K<2.53548$; at $K=1$ it is about $0.200805$. Unknown actual kurtosis does not supply an observable radius.

## 5. Direct one-sided component calculation (T12)

### One general one-sided lemma

For an unbiased scalar estimator $\widehat\theta$ of $\theta$ with finite variance, Cantelli gives

\[
\Pr(\theta-\widehat\theta\ge t)
\le\frac{\operatorname{Var}(\widehat\theta)}{\operatorname{Var}(\widehat\theta)+t^2},\qquad t>0.
\]

Equivalently, for $0<\delta<1$,

\[
\Pr\!\left(\theta\le\widehat\theta+
\sqrt{\frac{1-\delta}{\delta}\operatorname{Var}(\widehat\theta)}\right)\ge1-\delta.
\]

A proved variance upper bound can replace the variance in this radius. To prove the tail inequality, put $Y=\theta-\widehat\theta$. Markov applied to $(Y+b)^2$ gives $(v+b^2)/(t+b)^2$, where $v=\operatorname{Var}(Y)$; choosing $b=v/t$ gives $v/(v+t^2)$. Zero variance means a deterministic equality and needs no division by $t=0$.
For a fixed positive-variance action, define only

\[
V_i=\frac{(X_i-\mu)^2}{\sigma^2},\qquad
\bar V=\frac1s\sum_iV_i.
\]

Then $\mathbb EV_i=1$ and $\operatorname{Var}(\bar V)=(K-1)/s$. Substituting directly into the one-sided lemma gives

\[
\boxed{\Pr(\bar V\le1-t)
\le\frac{K-1}{K-1+st^2}
\le\frac{14}{14+st^2},\qquad t>0.}
\]

The second inequality uses the existing degree-two result $K\le15$. For $0<t<1$ and $s\le32$, the last upper bound is strictly greater than $14/(14+32)=7/23\approx0.304348$. Thus this conservative bound cannot certify a failure target of 0.05. This is a floor on the calculated probability upper bound, not on actual failure probability. If $K=1$, $V_i=1$ almost surely and the exact lower-tail probability is zero.

No truncation cutoff, bias estimate, or structural norm ratio is needed. This controls the individual squared-deviation component, not the complete sample variance:

\[
\frac{\widehat\sigma_s^2}{\sigma^2}
=\frac{s}{s-1}\left[\bar V-\frac{(\bar X-\mu)^2}{\sigma^2}\right].
\]

The subtracted sample-mean correction still requires control. Normalization by unknown $\mu,\sigma$ is for analysis, not an observable decision rule. The earlier frozen truncation–Bernstein construction and its 0.81873 upper-bound floor remain valid historical results; they are not rerun or silently replaced by new experimental evidence.

## 6. Paid acceptance and its limits

For general fixed counts, a simultaneous directed event supports acceptance when

\[
\widehat\sigma_{a,s}^2\le
\frac{1-\varepsilon_{a,-}}{1+\varepsilon_{0,+}}
\frac{\ell_a}{\ell_0}\widehat\sigma_{0,s}^2,
\qquad 0\le\varepsilon_{a,-}<1,\quad \varepsilon_{0,+}\ge0.
\]

For the paid candidate identify $\ell_a=\ell_{\rm paid}=m-c_{\rm pre}-s$, while the original baseline has $\ell_0=m-c_0$. Positive counts are required. This rule chains the candidate risk upper bound to the original-baseline risk lower bound. It controls acceptance together with harm, not the same failure probability conditional on acceptance. Returning to the baseline basis after paid checking does not refund queries, so accepted-action safety is distinct from complete-policy safety. The frozen implementation's abstention rules and numerical outputs are unchanged.

## 7. Current proof ledger

- **Proved:** exact sample-variance moments; explicit pair decomposition; quadratic-chaos moment bounds; simultaneous conservative Chebyshev; direct Cantelli component bound; paid-denominator acceptance implication.
- **Valid but too loose on the stated grid:** the 15-based joint Chebyshev bound and the displayed 14-based component Cantelli bound.
- **Incomplete:** a useful observable full-sample-variance certificate at this budget, including the sample-mean correction; useful complete-policy safety.
- **Historical and still valid:** the originally audited 81-based Chebyshev and frozen truncation–Bernstein constructions.

## Historical supporting construction, retained October 15, 2026

The remainder is the earlier Phase 1D/2A derivation, preserved with its original local symbols and frozen constants. Its $h_1,h_2$ are the two functions already substituted explicitly above; its pre-certification $\mathcal G$ corresponds to current $\mathcal F$, and $\Delta_R$ is current $\Delta$. These historical symbols are not additional current quantities. The original threshold grid and probability-bound floor are unchanged.

## 10. Phase 1D extension: analytic no-go for the frozen linear-tail route

Phase 1D asks whether a sharper large-deviation inequality can at least control
the necessary nondegenerate Hoeffding projection.  It does not change the
sample-variance estimator or analyze the canonical remainder.

Let

\[
H=RAR,
\qquad
C=H-\operatorname{diag}(H),
\qquad
Z=g^TCg,
\]

where $C$ is symmetric and zero diagonal.  On the positive-variance branch,

\[
\sigma^2=\operatorname{Var}(g^THg\mid\mathcal G)=2\lVert C\rVert_F^2>0,
\qquad
\kappa=\frac{\lVert C\rVert_2}{\lVert C\rVert_F}\in(0,1].
\]

Theorem 2, equation (8), of Cortinovis and Kressner gives

\[
\Pr(|g^TCg|\ge t\mid\mathcal G)
\le
2\exp\!\left(
-\frac{t^2}{8\lVert C\rVert_F^2+8t\lVert C\rVert_2}
\right).
\]

Substituting $t=u\sigma$ and defining $V=Z^2/\sigma^2$ yields

\[
\Pr(V\ge v\mid\mathcal G)
\le
p_\kappa(v)
:=
\min\!\left\{
1,
2\exp\!\left[-\frac{v}{4+4\sqrt{2v}\kappa}\right]
\right\}.
\]

This is an upper large-deviation bound.  It is not a lower-tail or small-ball
bound for $Z^2$.

The first Hoeffding projection satisfies

\[
\frac{(2/s)\sum_i h_1(X_i)}{\sigma^2}
=
\frac1s\sum_{i=1}^s
\left(\frac{Z_i^2}{\sigma^2}-1\right)
=:L_s.
\]

For $V^{(T)}=\min\{V,T\}$, the frozen truncation analysis uses

\[
\beta_\kappa(T)
=
4e^{-a_{\kappa,T}\sqrt T}
\left(
\frac{\sqrt T}{a_{\kappa,T}}
+
\frac1{a_{\kappa,T}^2}
\right),
\qquad
a_{\kappa,T}
=
\frac1{4\sqrt2\kappa+4/\sqrt T},
\]

and the capped-variance envelope

\[
\nu_\kappa(T)
=
\min\!\left\{
81,
\frac{T^2}{4},
81-\max\{0,1-\beta_\kappa(T)\}^2
\right\}.
\]

### Proposition 10.1: frozen variance-envelope floor

For every $\kappa\in(0,1]$ and every frozen cap $T\ge64$,

\[
\boxed{80\le\nu_\kappa(T)\le81.}
\]

Indeed, $T^2/4\ge1024$, while

\[
0\le\max\{0,1-\beta_\kappa(T)\}\le1
\]

implies that the third entry in the minimum belongs to $[80,81]$.

### Theorem 10.2: lower-tail no-go for the frozen truncation--Bernstein family

Let $s\le32$, $0<\varepsilon<1$, $\kappa\in(0,1]$, and let $T\ge64$ be one of
the frozen caps.  If $\beta_\kappa(T)<\varepsilon$, put

\[
x=\varepsilon-\beta_\kappa(T)\in(0,1).
\]

The frozen one-sided Bernstein expression is

\[
D_{s,\kappa}(\varepsilon,T)
=
\exp\!\left[
-\frac{s x^2}{2(\nu_\kappa(T)+x/3)}
\right].
\]

By Proposition 10.1 and $x<1$,

\[
0<
\frac{s x^2}{2(\nu_\kappa(T)+x/3)}
<
\frac{s}{160}.
\]

Consequently,

\[
\boxed{
D_{s,\kappa}(\varepsilon,T)
>
e^{-s/160}
\ge
e^{-0.2}
\approx0.8187307531.
}
\]

If $\beta_\kappa(T)\ge\varepsilon$, the cap supplies no certificate and its
reported probability bound is one, so the same obstruction remains.  The
largest declared directed component probability is $0.10/2=0.05$.  Hence no
frozen sample size, cap, structural ratio, or failure allocation closes this
candidate-underestimation bound.

The theorem is `PROVED` for this explicit bound family, and its deterministic
verdict is `STRONG LINEAR NO-GO`.

This is route-specific.  It does not prove that ordinary sample variance, a
different confidence construction, or realized-risk certification is
universally impossible.  Since this necessary linear component already fails,
Phase 1D does not analyze the canonical $h_2$ term.

For a directed decision, only the candidate-underestimation radius has the
algebraic requirement $\varepsilon_{a,-}<1$.  A baseline-overestimation radius
may be any finite nonnegative number, although a large value is practically
weak.  A future direct target is the common-probe risk difference

\[
\widehat\Delta_R
=
\binom{s}{2}^{-1}
\sum_{i<j}
\left[
\frac{(X_{a,i}-X_{a,j})^2}{2\ell_a}
-
\frac{(X_{0,i}-X_{0,j})^2}{2\ell_0}
\right],
\]

whose one-sided analysis may retain covariance cancellation discarded by two
separate confidence intervals.  That theorem remains `OPEN`.
