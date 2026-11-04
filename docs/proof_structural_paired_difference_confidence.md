# Phase 2C Proof Note: Structural Priors for Direct Paired Rademacher Risk Difference

**Author**: Yit Xiaang Ztang  
**Faculty Advisor**: Prof. Swati Padmanabhan  
**Date**: September 7, 2026  
**Classification**: `PROVED UNDER PRIOR AND NESTING` (Theorem 16), `PROVED` (corrected Theorem 17), and `PROVED ROUTE-SPECIFIC BOUNDARY` (corrected Theorem 18).

**Recovery audit, 2026-09-14:** Theorem 16 is conditional on the supplied prior and nested bases; a finite radius need not permit acceptance. Theorem 17's fourth-moment expansion below is corrected by direct combinatorial counting. Theorem 18 is a route-specific threshold, not an impossibility theorem for empirical certification. Earlier versions are retained in `results/recovery_20260914/before/`.

**Current exposition, 2026-10-15:** Actual kurtosis remains an exact moment ratio. The existing degree-two bound 15 now sharpens the norm-prior per-pair variance constant from 164 to 32. The certificate is stated with an even number $s$ of queries and $s/2$ pairs. The original 164 implementation and numerical records remain historical and unchanged. All original prior, nesting, freshness, cost and failure-budget conditions remain.

---

The conditional risk is a function of **both** the basis and the final count: $\mathcal R_G(Q,\ell)=2E_G(Q)/\ell$ and $\mathcal R_R(Q,\ell)=2E_R(Q)/\ell$. After fixing the final-probe law, suppress its subscript and write $\mathcal R(Q,\ell)$. At construction width $q$, the allocation specialization is $\mathcal R(q):=\mathcal R(Q_q,\ell_q)$, with accepted rank $r_q$ and $\ell_q=m-q-r_q$ before any extra checking charge. For certification action $x$, put $R_x:=R_{Q_x}$, $H_x:=H_{Q_x}$ and $\mathcal R_x:=\mathcal R_R(Q_x,\ell_x)=\sigma_x^2/\ell_x$. The paid specialization uses $\ell_a=m-c_{\rm pre}-s$, while the original baseline uses $\ell_0=m-c_0$; actual committed costs replace the simple construction ledger when checking is included.

## 1. Context and Problem Statement

In **Phase 2B**, we proved that disjoint common-probe pairs yield conditionally i.i.d. signed observations:
\[
D_j = \frac{(X_{a,2j-1} - X_{a,2j})^2}{2\ell_a} - \frac{(X_{0,2j-1} - X_{0,2j})^2}{2\ell_0}, \qquad j = 1, \dots, s/2,\qquad s\ge2\text{ even}
\]
with exact conditional expectation:
\[
\mathbb{E}[D_j \mid \mathcal F] = \Delta = \frac{\sigma_a^2}{\ell_a} - \frac{\sigma_0^2}{\ell_0}.
\]
Under the strict data-only contract, $v_D = \operatorname{Var}(D_j \mid \mathcal F)$ had to be bounded using only the worst-case degree-4 Boolean hypercontractive factor $\mathbb{E}[P_j^4] \le 6561 v_D^2$. This caused the relative scale estimation radius $\varepsilon_v$ to exceed 90 on all frozen probe budgets $s \in \{4, 8, 16, 32\}$, yielding the verdict `PROVED BUT BUDGET-VACUOUS`.

**Phase 2C Objective**: Study finite, computable one-sided confidence radii for $\Delta$ under explicit structural priors. Finiteness alone does not establish useful acceptance or resolve the query cost of certification.

---

## 2. Setting and Notation

Condition on the pre-certification $\sigma$-algebra $\mathcal F$, which contains the symmetric matrix $A \in \mathbb{R}^{d \times d}$, orthonormal bases $Q_a \in \mathbb{R}^{d \times r_a}, Q_0 \in \mathbb{R}^{d \times r_0}$, residual projectors $R_x = I - Q_x Q_x^T$, and positive residual probe denominators $\ell_a, \ell_0 > 0$.

Define the residual matrices and their off-diagonal components:
\[
H_x = R_x A R_x, \qquad C_x = H_x - \operatorname{diag}(H_x), \qquad x \in \{a, 0\}.
\]
Let $g \in \{\pm 1\}^d$ be an i.i.d. coordinate-Rademacher probe. Then:
\[
X_x = g^T H_x g = \operatorname{tr}(H_x) + g^T C_x g.
\]
The centered variable $Z_x = X_x - \mathbb{E}[X_x] = g^T C_x g$ is a degree-2 multilinear Rademacher chaos with exact variance:
\[
\sigma_x^2 = \operatorname{Var}(X_x \mid \mathcal F) = 2 \|C_x\|_F^2 = 2 \sum_{i \ne j} (H_x)_{ij}^2 \le 2 \|H_x\|_F^2.
\]

---

## 3. Theorem 16: Norm-Envelope Structural Certificate (`PROVED`)

**Assumptions.** Before certification, $\mathcal F$ fixes both actions, their positive final counts, a valid finite bound $\|H_0\|_F\le M_0$, and nesting $R_aR_0=R_a$. Use an even integer $s\ge2$ of fresh iid common coordinate-Rademacher probes, forming $s/2$ disjoint pairs. Construction caches are already paid; each new common probe costs one query. Set

\[
D_j=\frac{(X_{a,2j-1}-X_{a,2j})^2}{2\ell_a}
-\frac{(X_{0,2j-1}-X_{0,2j})^2}{2\ell_0},\qquad
\bar D=\frac2s\sum_{j=1}^{s/2}D_j.
\]

These observations have conditional mean $\Delta=\sigma_a^2/\ell_a-\sigma_0^2/\ell_0$. Within-pair action dependence is retained; distinct pairs are independent. The disjoint-pair average $\bar D$ and the all-pairs statistic $\widehat\Delta$ are distinct estimators of the same target. For the paid comparison, $\ell_a=\ell_{\rm paid}=m-c_{\rm pre}-s$ and $\ell_0=m-c_0$; final estimation uses separate fresh probes.

**Statement.** For $0<\delta<1$,

\[
\boxed{\Pr\!\left(\Delta\le\bar D+
8M_0^2\left(\frac1{\ell_a}+\frac1{\ell_0}\right)
\sqrt{\frac{1-\delta}{s\delta}}\right)\ge1-\delta.}
\]

**Proof.** Nesting and symmetry imply $H_a=R_aH_0R_a$, hence $\|H_a\|_F\le\|H_0\|_F\le M_0$ and $\sigma_x^2\le2M_0^2$ for each action. The variable $(X_1-X_2)^2/2$ is exactly sample variance at sample size two. The exact moment identity therefore gives

\[
\operatorname{Var}\!\left(\frac{(X_1-X_2)^2}{2}\right)
=\frac{K+1}{2}\sigma^4\le8\sigma^4,
\]

using the already proved degree-two bound $K\le15$. A zero-variance contribution is deterministic and needs no kurtosis ratio. The triangle inequality for centered $L^2$ norms, which does not require independence between the two actions, gives

\[
\operatorname{Var}(D_j)
\le8\left(\frac{\sigma_a^2}{\ell_a}+\frac{\sigma_0^2}{\ell_0}\right)^2
\le32M_0^4\left(\frac1{\ell_a}+\frac1{\ell_0}\right)^2.
\]

Averaging $s/2$ independent pairs divides this variance by $s/2$. Substitute the resulting bound into Cantelli to obtain the displayed radius. If $M_0=0$, both residuals vanish and the zero-radius statement is deterministic.

**Scope.** The constant 32 sharpens the original valid constant 164: the moment multiplier 8 replaces 41 by using $K\le15$ instead of $K\le81$. Neither inequality is a bound on the kurtosis of the degree-four variable $D_j-\Delta$, whose generic fourth-moment factor remains 6561. No old numerical grid or algorithm is changed.

Accepting only when the displayed upper bound is nonpositive controls the joint event of acceptance and $\Delta>0$. It does not give the same failure probability conditional on acceptance or certify paid fallback. Multiple candidates/stages require simultaneous failure allocation. A probabilistic norm prior contributes its own failure allowance; any queries used to obtain it must be charged. Finiteness alone does not prove useful acceptance or affordable prior acquisition.

---

## 4. Theorem 17: Structural Chaos Kurtosis Refinement (`PROVED`)

### Statement
Let $C \in \mathbb{R}^{d \times d}$ be nonzero, symmetric, and zero diagonal. Define $\kappa = \|C\|_2/\|C\|_F \in (0,1]$. For $C=0$, the fourth moment is zero and no ratio is defined.
The fourth moment of the Rademacher chaos $Z = g^T C g$ satisfies:
\[
\boxed{\mathbb{E}[Z^4] \le (3 + 12 \kappa^2) \sigma^4 \le 15 \sigma^4,}
\]
where $\sigma^2 = 2 \|C\|_F^2$.

In particular:
1. As effective rank $r_{\text{eff}}(C) = 1/\kappa^2 \to \infty$ ($\kappa \to 0$), the kurtosis ratio $\frac{\mathbb{E}[Z^4]}{\sigma^4} \to 3$, approaching the Gaussian standardized fourth moment; this is not a distributional Gaussian limit theorem.
2. The universal envelope is at most $15$. The endpoint $\kappa=1$ is a conservative envelope endpoint, not a realizable nonzero rank-one symmetric zero-diagonal matrix.

### Proof
Expand $Z = \sum_{i \ne j} C_{ij} g_i g_j$. Because $C$ is symmetric with zero diagonal:
\[
Z^2 = \sum_{i \ne j} \sum_{k \ne l} C_{ij} C_{kl} g_i g_j g_k g_l.
\]
Write $Z=\sum_{i<j}a_{ij}g_ig_j$ with $a_{ij}=2C_{ij}$. In the fourth-power expansion a product survives expectation exactly when every vertex has even degree. The possible edge multisets are one edge repeated four times, two distinct edges each repeated twice, or a simple four-cycle. Their permutation counts are respectively $1$, $6$, and $24$. Thus, with each undirected four-cycle counted once,
\[
\mathbb E Z^4=\sum_e a_e^4+6\sum_{e<f}a_e^2a_f^2+24\sum_{\text{four-cycles}}\prod_{e\text{ in cycle}}a_e.
\]
Expanding $\operatorname{tr}(C^4)$ into closed four-step walks (a single edge, two-edge wedges, and four-cycles) gives the exact identity
\[
\mathbb{E}[Z^4] = 3 \sigma^4 + 48 \operatorname{tr}(C^4) - 96 \sum_i (C^2)_{ii}^2 + 32 \sum_{i,j} C_{ij}^4.
\]
Put $F^2=\|C\|_F^2$, $R=\sum_i(\sum_j C_{ij}^2)^2$, and $J=\sum_{ij}C_{ij}^4$. Since $J\le R$, the correction $-96R+32J$ is nonpositive. Also
\[
\operatorname{tr}(C^4) \le \|C\|_2^2 \|C\|_F^2 = \kappa^2 \|C\|_F^4 = \frac{1}{4} \kappa^2 \sigma^4.
\]
Consequently,
\[
\mathbb E Z^4\le 3\sigma^4+48\operatorname{tr}(C^4)\le(3+12\kappa^2)\sigma^4.
\]
For the asserted limit, $R\le\|C\|_2^2F^2=\kappa^2F^4$ also yields $\mathbb E Z^4/\sigma^4\ge3-24\kappa^2$. Squeezing proves convergence to 3 as $\kappa\to0$. This theorem concerns degree-two $Z$; it does not supply the kurtosis of the degree-four signed-pair variable $D_j-\Delta$. $\blacksquare$

---

## 5. Theorem 18: The Scale Estimation Feasibility Boundary (`PROVED ANALYTIC LIMIT`)

### Statement
For $v_D>0$, define the actual conditional kurtosis of $P_j=D_j-\Delta$ by $K_D=\mathbb{E}[P_j^4\mid\mathcal F]/v_D^2$. For $n\ge2$ conditionally iid scalar observations (using $s=2n$ probes when these are disjoint signed pairs), the sample-variance identity is exactly
\[
\frac{\operatorname{Var}(S_D^2 \mid \mathcal F)}{v_D^2} = A_n \triangleq \frac{K_D - (n-3)/(n-1)}{n}.
\]
When $v_D=0$, the sample variance is deterministically zero and the kurtosis ratio is left undefined. For positive variance the relative calculation eliminates the unknown scale, but a computable confidence radius still requires known information about $K_D$. A known numerical upper bound may be substituted into $A_n$ to obtain a conservative radius; its boundary then describes that substitution, not the exact kurtosis of every signed-pair observation.

Let $\delta_{\text{scale}} \in (0, 1)$ be the allocated scale failure probability.  
Then the relative confidence radius $\varepsilon_v = \sqrt{A_n / \delta_{\text{scale}}}$ is strictly non-vacuous ($\varepsilon_v < 1$) if and only if the sample size satisfies:
\[
\boxed{\delta_{\text{scale}}n(n-1)>(K_D-1)(n-1)+2,\qquad n\ge2.}
\]

This follows by multiplying $A_n<\delta_{\text{scale}}$ by the positive quantity $n(n-1)$. Equivalently $n$ exceeds the larger root of
\[
\delta_{\text{scale}}n^2-(\delta_{\text{scale}}+K_D-1)n+K_D-3=0.
\]
The implementation finds the smallest integer satisfying the strict polynomial inequality using exact decimal rational arithmetic. Since $A_n=(K_D-1)/n+2/[n(n-1)]$ decreases strictly for $K_D\ge1$, binary search returns the unique minimum. The earlier expression $(K_D-1)/\delta_{\text{scale}}+1$ was not the exact boundary.

### Consequence for Small Probe Budgets ($s \le 32$)
1. **Substituting Phase 2B's known bound $K_D\le6561$**:
   For $\delta_{\text{joint}} = 0.10 \implies \delta_{\text{scale}} = 0.05$:
   \[
   n_{\min}(6561, 0.05)=131{,}201.
   \]
   Since $s \le 32 \implies n \le 16$, the data-only route misses feasibility by four orders of magnitude ($16 \ll 131{,}201$).
2. **Substituting the illustrative assumed bound $K_D\le3$**:
   This is an illustrative input, not a consequence of Theorem 17 for signed pairs:
   \[
   A_{41}=1/20=0.05,\qquad n_{\min}(3,0.05)=42,\qquad s_{\min}=84.
   \]
   At $n = 16$ ($s = 32$), $A_{16} = (3 - 13/15)/16 \approx 0.133$, yielding $\varepsilon_v = \sqrt{0.133 / 0.05} \approx 1.63 > 1$.
3. **Route-specific conclusion**:
   For any numerical upper bound of at least three substituted into this radius at $\delta_{\text{scale}}=0.05$, the resulting conservative radius exceeds one for $n\le16$. This does not assert $K_D\ge3$: nondegenerate random variables need not have kurtosis at least three (a centered Rademacher variable has kurtosis one). Neither this calculation nor Theorem 17 proves that all empirical certification is impossible or that a norm prior is necessary. A norm envelope is one sufficient additional assumption; useful acceptance and the cost of obtaining that envelope remain separate questions. When a relative radius is at least one, the finite variance upper bound fails through this inversion; the lower bound $S_D^2/(1+\varepsilon_v)$ remains valid.

---

## 6. Summary of Classification

| Theorem | Description | Mathematical Status | Operating Regime |
| :--- | :--- | :--- | :--- |
| **Theorem 16** | Norm-Envelope Cantelli Certificate | `PROVED UNDER PRIOR AND NESTING` | Finite radius for even $s\ge2$; useful acceptance not established |
| **Theorem 17** | Chaos Kurtosis vs. Effective Rank $\kappa$ | `PROVED` | Refines 81 down to $3 + 12\kappa^2$ |
| **Theorem 18** | Chebyshev Feasibility Threshold | `PROVED ROUTE-SPECIFIC BOUNDARY` | Exact strict inequality above; no universal impossibility claim |
