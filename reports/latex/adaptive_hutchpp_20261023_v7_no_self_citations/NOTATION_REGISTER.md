# Report notation and historical correspondence — v7, 23 October 2026

The main report defines symbols once at first use. The self-contained supplement has its own lookup register in `supplement_sections/notation_register.tex`; `sections/notation_register.tex` preserves the v3 register. This file translates current prose, preserved evidence and exact Lean signatures. It does not add notation to the PDF or silently rename formal declarations.

## Current report contract

| Object | Current report notation | Meaning |
|---|---|---|
| Query counts | \(m,q,r,s,\ell\) | Total budget; attempted sketch width; accepted rank; checking count; fresh-final count. Width and rank may differ. |
| Generic residual | \(R=I-QQ^\top,\ H=RAR\) | One fixed orthonormal basis \(Q\); do not add a Q subscript merely to repeat its argument. |
| Action residual | \(R_x,H_x\), \(x\in\{0,a\}\) | Baseline and candidate projectors/matrices. |
| Width-indexed residual | \(R_q,H_q\) | The corresponding width-indexed construction, locally defined. |
| Original and paid counts | \(\ell_0=\ell_{\rm original}=m-c_0,\ \ell_a=\ell_{\rm paid}=m-c_{\rm pre}-s\) | Original unstarted baseline versus either already-paid selected branch; all counts positive. |
| Probe arrays | \(\widetilde g_i\), \(g_j\) | Fresh checking vectors and separate independent fresh-final vectors. |
| Checking observations/mean | \(X_{x,i}=\widetilde g_i^\top H_x\widetilde g_i,\ \overline X_x\) | Scalar observation and its checking-batch mean. |
| Single-probe variance | \(\sigma_x^2=2\|\operatorname{off}(H_x)\|_F^2\) | Population variance of one coordinate-sign quadratic observation; \(\sigma_x^4=(\sigma_x^2)^2\). |
| Checking sample variance | \(\widehat\sigma_{x,s}^{\,2}\) | \(\sum_i(X_{x,i}-\overline X_x)^2/(s-1)\), not a final-estimator MSE. No additional \(S_x^2\) alias is used in current prose. |
| Frozen final risk | \(\mathcal R_x=\sigma_x^2/\ell_x\) | MSE averaged over fresh final vectors for that basis/count. A Gaussian comparison retains its explicit law label. |
| Risk target | \(\Delta=\sigma_a^2/\ell_a-\sigma_0^2/\ell_0\) | Candidate minus named baseline risk; original and already-paid comparators are distinguished explicitly. |
| All-pairs estimate | \(\widehat\Delta\) | Sample-variance contrast. The overlapping pairs are dependent. |
| Disjoint-pair estimate | \(\overline D\) | Average of independent disjoint-pair contrasts; same target but a different statistic. |
| Observed norm certificates | \(\widehat M_{x,s}^{\,2}\) | \(\max_i\|H_x\widetilde g_i\|_2^2/\vartheta\). Baseline and candidate certificates differ. |
| Confidence endpoints | \(U_{\rm old},U_{\rm sep}\) | Historical observable baseline-norm endpoint and candidate-sensitive endpoint; neither is a new name for historical T13. |
| Certified scalar range | \(W_x\) | Population range width; an observed range carries a hat. Neither is a residual projector. |
| Offline risk curves | \(\mathcal R\) with locally declared arguments/qualifiers | Scalar risks and empirical/population curves; ordinary R remains a projector. |
| Offline cap loss | \(\operatorname{Excess}_b,\widehat{\operatorname{Excess}}_{25}\) | Relative excess for a cap; distinct from signed MSE difference \(\Delta\). |
| Local paired envelope/bases | \(V_{\rm pair},Q_{\rm ref},Q_{\rm tar}\) | Paired-variance envelope and explicitly named reference/target bases. |

Different Gaussian/Rademacher energies, centered observations, true/empirical moments, certified/observed ranges and original/paid risks remain different objects. Simplification does not mean identifying them.

## Preserved sources and formal spellings

| Preserved source | Historical form | Current correspondence and limit |
|---|---|---|
| Original / October 19 / October 22 v1 report | \(R_Q,H_Q\), \(\mathcal R_R(Q,\ell)\) | Generic \(R,H\), or action/width indices when comparing several bases. Rademacher law is stated once; a genuine Gaussian comparison keeps its label. |
| Negative-U proof records and v38 slides | \(S_0^2\), \(S_b^2\) | \(\widehat\sigma_{0,s}^{\,2}\), \(\widehat\sigma_{b,s}^{\,2}\): the same ordinary checking sample variance. Public formal function names are preserved. |
| Negative-U records | \(g_i\), \(\theta\), `La`, `L0` | Checking \(\widetilde g_i\), \(\vartheta\), final counts \(\ell_a,\ell_0\). These are notation correspondences, not new random laws. |
| Delta upper-bound note | \(\widehat M_s^{\,2}\) | Baseline certificate \(\widehat M_{0,s}^{\,2}\); do not substitute the candidate certificate without the appropriate proof. |
| Negative-U note | \(\widehat M_a^2\) | Candidate certificate \(\widehat M_{a,s}^{\,2}\). The endpoint reads observed products, not a true unknown norm. |
| Older count aliases | `D`, `L`, `L0`, `original`, `paid` | Corresponding \(\ell\), \(\ell_{\rm paid}\), \(\ell_0\) according to the typed source context. The typed contrast $D_j$ and locally defined projector energy $D(Q)$ remain distinct; neither denotes a final-probe count. |
| Lean variance parameters | `candidateVariance`, `baselineVariance`, `variance` | \(\sigma_a^2,\sigma_0^2,\sigma^2\). Squaring the parameter gives \(\sigma^4\), not \(\sigma^2\). |
| Lean prior/count parameters | `priorSq`, `candidateProbes`, `baselineProbes` | \(M_0^2,\ell_a,\ell_0\), with the original/paid comparator specified. |
| Lean `samples` | Module-specific count | Checking count s in the paired envelope; separate scale-observation count in ScaleBoundary. They are not automatically equal. |
| Offline historical cap loss | \(\Delta_b,\widehat\Delta_{25}\) in the local cap analysis | \(\operatorname{Excess}_b,\widehat{\operatorname{Excess}}_{25}\); preserve population/empirical distinctions and dataset column names. |
| Mathematical Chain companion | Dated conditional-F convention and translation plan | Background source. Later fixed-model negative-U signatures govern completed scope; the new measurable-history lift remains open. |
| Beamer v38 | \(\theta,S_b^2,\widehat\sigma_b^2\) | Corresponding report \(\vartheta,\widehat\sigma_{b,s}^{\,2}\). The deck and its historical audits are preserved unchanged. |

A source's `UCB_Delta` is translated by its actual formula and assumptions: known-envelope all-pairs, capped observable old endpoint and U_sep are distinct routes. No blanket alias replacement identifies them.

## Probability and policy scope

Pre-checking information \(\mathcal F\) fixes actions/counts in the conditional exposition. Post-selection information \(\mathcal G\) precedes independent fresh-final estimation. The newly checked negative-U theorem is a fixed finite sign-model result; this notation does not prove its general measurable-history extension.

Coverage, probability of a negative endpoint and complete paid-policy MSE are separate claims. Rejection does not refund construction/checking calls. The theorem concerns MSE, not each realization's squared trace error. Multiple candidates, tuning or stopping stages need their own joint error control.

## Average-case allocation extension

| Symbol | Meaning |
|---|---|
| omega; Q_q, r_q, H_q | Construction outcome and width-indexed basis, accepted rank and residual. |
| v(A,omega,q) | Single-probe variance normalized by that matrix's Frobenius norm squared; not a final-estimator risk. |
| J_m(q) | Population normalized MSE, E[v/(m−q−r_q)]; keep random rank inside E. |
| Vbar(q); d(q) | Expected normalized single-probe variance and its adjacent drop; mean shape, not individual shape. |
| B(q) | Local proof margin (m−2q)d(q)−2Vbar(q), defined only on its stated finite range. |
| J(alpha), Jhat(alpha) | Population policy risk and recorded/reference mean for the same declared budget mixture. Policy fractions are distinct from the local spectral-decay exponent. |
| k | Interior width in the mean theorem; explicitly retyped as selected policy in the separate transfer statement. |
| eta_alloc | Additive allocation near-minimum tolerance, distinct from spectral-floor eta. |

Almost-sure full rank and no extra costs are prerequisites of J_m=Vbar/(m−2q), not conclusions from recorded full ranks. The main and supplement use identical new symbols.

## U_sep condition clarification

The descriptive count alias ell_original identifies ell_0, not an additional budget. The endpoint uses fixed tuning vartheta in (0,1) and delta_L>0; a 95% statement further requires total failure allowance at most .05. Its iid checks have independent fair, unnormalized +/-1 coordinates and can be shared across actions. Full Ag/AQ caches suffice for the displayed reconstruction route, but are not universal endpoint inputs. See USEP_CONDITION_SCOPE.md for application, raw-theorem, detection and complete-policy scopes.

## Bibliography-only revision, 23 October 2026

Self/project-record citations are removed from both PDFs and the active bibliography. Internal evidence/source mappings and historical source records remain for traceability; external references, assumptions, mathematics and formal-verification scope are unchanged. Prior released-edition records are preserved in provenance/v6_records/.
