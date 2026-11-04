# Common Notation for the Adaptive Hutch++ Proofs

## Current research report — 2026-10-22 (v3)

Use the [research-edition source](../reports/latex/adaptive_hutchpp_20261022_v3_research_report/README.md) and [versioned delivery](../../../deliverables/UROP_Final_Deliverables_20261022_v3_Research_Report) for the current report. The PDF presents the mathematical argument and concise numerical evidence. Former Section 10's internal verification material, the evidence-source catalog and development/provenance details are retained in companion records, outside the PDF.

The [notation correspondence](../reports/latex/adaptive_hutchpp_20261022_v3_research_report/NOTATION_REGISTER.md), [claim/source table](../reports/latex/adaptive_hutchpp_20261022_v3_research_report/CLAIM_TO_SOURCE.md) and [validation record](../reports/latex/adaptive_hutchpp_20261022_v3_research_report/VALIDATION_RECORD.md) accompany the source. Scientific assumptions, original-versus-paid comparisons and empirical/theoretical distinctions remain. Earlier editions, experimental data/figures, proof packages and exact public declarations are preserved. This editorial revision runs no new experiment, matrix-vector query or Lean build.

Earlier current-version pointers and dated notes below are historical where this update supersedes them. The [tracker](../../../UROP_TRACKER.md) remains the scientific source of truth.

The ledger below is the preserved October 15 proof-note vocabulary. In new integrated prose use generic R,H or the action/width-indexed forms; checking sample variance has the single hatted sigma form. Historical S0-squared, R_Q/H_Q and count aliases are translated by the current correspondence, not introduced as extra report symbols.


This file is the notation ledger for all formal proof notes in this directory. Updated October 15, 2026. A symbol should not be reused for a different mathematical object without an explicit local warning.

| Symbol | Meaning |
|---|---|
| $A\in\mathbb R^{d\times d}$ | target matrix; symmetry or positive semidefiniteness is stated when required |
| $m$ | total matrix-vector query budget |
| $b$ | deterministic pilot size at one candidate stage |
| $B$ | random stopped pilot size |
| $N_{\mathrm{stg}}$ | number of candidate pilot stages |
| $j$ and $J$ | deterministic and random stage indices, respectively |
| $q$ | final target sketch width, with $B\le q$ |
| $q_0$ | feasible Standard-Hutch++ baseline sketch width |
| $S\in\mathbb R^{d\times q}$ | sketching matrix; $S=[S_{\mathrm{pilot}},S_{\mathrm{extra}}]$ when pilot columns are reused |
| $Y=A S$ | range-finding sample matrix |
| $Q\in\mathbb R^{d\times r}$ | final orthonormal basis |
| $r=r_{\mathrm{actual}}$ | realized basis rank in the allocation and risk proofs |
| $k$ | true signal/knee rank in the ideal step-spectrum proofs |
| $p=b-k$ | number of post-knee oversampling columns in the step-spectrum proofs |
| $r_Y=\operatorname{rank}(Y)$ | sample-matrix rank in the step-spectrum proof |
| $p_Y=r_Y-k$ | realized number of post-knee Ritz positions; $p_Y=p$ when $S$ has full column rank and $A\succ0$ |
| $s_i$ | singular values of $U^T Q$ in the principal-angle proof; lowercase $s_i$ is not the sketch matrix |
| $\ell=m-q-r$ | residual probe count |
| $P=QQ^T$ and $R=I-P$ | captured-subspace and residual orthogonal projectors |
| $\mathcal F$ | information fixing actions, counts and costs before certification |
| $\mathcal G$ | information fixing the selected action before separate fresh final estimation |
| $s$ | fixed number of certification queries; even s gives s/2 disjoint pairs |
| $R_x=R_{Q_x}$ and $H_x=R_xAR_x$ | action-indexed residual projector and matrix |
| $\Delta=\sigma_a^2/\ell_a-\sigma_0^2/\ell_0$ | conditional candidate-minus-original-baseline risk |
| $\ell_a=\ell_{\rm paid}=m-c_{\rm pre}-s$ | paid candidate final count |
| $K=\mu_4/\sigma^4$ | actual positive-variance kurtosis; action index suppressed when fixed |
| $\mathcal E$ | simultaneous coverage event, distinct from residual energy |
| $g_1,\ldots,g_\ell$ | fresh residual probes |
| $\delta$ | probability-of-failure level |
| $\mathcal R_G(Q,\ell),\mathcal R_R(Q,\ell)$ | basis-and-count risks $2E_G(Q)/\ell,2E_R(Q)/\ell$ |
| $\mathcal R(q)=\mathcal R(Q_q,\ell_q)$ | allocation specialization after fixing probe law; $\ell_q=m-q-r_q$ before extra checking |
| $\mathcal R_x=\mathcal R_R(Q_x,\ell_x)$ | action specialization for fresh coordinate-Rademacher final probes |
| $\widehat{\mathcal R}_b(q)$ | pilot-stage estimate of $\mathcal R(q)$ |
| $T(q)=\sum_{i=q+1}^d\lambda_i^2$ | exact squared spectral-tail energy in the full-rank oracle model |
| $M(q)=(m-2q)\lambda_{q+1}^2-2T(q)$ | full-rank marginal risk quantity; $M(q)>0$ means the move $q\to q+1$ lowers oracle risk |
| $\widehat M_b(q),C_b^M(q)$ | pilot estimate of $M(q)$ and a stated confidence radius; construction of a computable valid radius remains open |
| $e_b(q)$ | simultaneous confidence radius for $\widehat{\mathcal R}_b(q)$ |
| $U_b^R(q),L_b^R(q)$ | upper and lower confidence bounds for $\mathcal R(q)$ |
| $a=(q,r)$ and $a_0=(q_0,r_0)$ | rank-aware candidate and baseline actions |
| $E_G(Q)=\|RAR\|_F^2$ | exact Gaussian residual energy for the realized basis |
| $E_R(Q)=\sum_{i\ne j}(RAR)_{ij}^2$ | exact Rademacher off-diagonal residual energy in the sampling coordinates |
| $M_X=\ell[E_X(Q)-E_X(Q')]-2E_X(Q)$ | realized successful-direction marginal for $X\in\{G,R\}$ |
| $(q,r,Q)\to(q+1,r+1,Q')$ | successful rank-aware transition; it consumes two residual-query slots |
| $(q,r,Q)\to(q+1,r,Q)$ | failed-rank transition; it consumes one residual-query slot |
| $\Delta_\alpha$ | exponential-slope estimation error; this is not a failure probability |
| $\gamma_{\mathrm{gap}}=\log\tau_{\mathrm R}$ | log Ritz-gap threshold |
| $\gamma_{\mathrm{shrink}}$ | soft-allocation shrinkage weight |
| $h$ | power/subspace-iteration depth in the optional power-iteration comparison |

## Reserved-symbol rule

Uppercase $S$ always denotes a sketching matrix. In particular, it is never used for a stopping-stage index. The step-spectrum proof uses the blocks
$$S_1=U^T S,\qquad S_2=U_\perp^T S,$$
while the random stopping-stage index is $J$ and the stopped pilot size is $B=b_J$.
