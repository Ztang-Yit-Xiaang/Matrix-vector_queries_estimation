# Independent audit of the completed spectral-floor mechanism study

Status: **PASS within the stated finite-grid and observed-path scope.** No unresolved issue blocks delivery of the completed study. This audit adds no experiments, refits, validation configurations, or theoretical allocation guarantees. Production scripts, data, figures and the research report were independently checked without editing them.

## Mathematical audit

For an orthonormal accepted basis Q, W=QQᵀ, P=I−W, h=diag(W), K=P B₀ P and normalized PSD component0≼B₀≼I, the audited identities are

- D=‖off(P)‖²=r−Σhᵢ²=Σhᵢ(1−hᵢ).
- C=⟨off(P),off(K)⟩=ΣhᵢKᵢᵢ, hence0≤C≤D and C²≤D T, with T=‖off(K)‖².
- E_R(Q;η)=η²D+(1−η)²T+2η(1−η)C.

The fixed-basis quadratic is convex and need not be monotone in η. A PSD A alone does not justify C≥0 if its chosen component B₀ is indefinite. Pure identity can acquire off-diagonal residual risk after deflation; the current manuscript already contains the antecedent example. These are structural explanations, not new universal allocation theorems.

Risk remains the pathwise rank-aware quantity2E_R/(m−q−r), averaged over sketches before minimizing a fixed q. The exact paired query-cost split values energy change at the new probe capacity and probe loss at the old energy. Its two terms sum exactly to the risk difference even when accepted ranks are random. Attribution depends on the declared order/reference. An optimized cross-floor comparison requires direct coefficient, same-q basis/rank, and target-allocation terms; the whole change is not a subspace effect.

The ideal-Haar expression was derived from spherical fourth moments and checked independently. It concerns ideal top-eigenvector deflation averaged over Haar U. It is neither the actual randomized range-basis formula nor a coordinate-Rademacher lower bound. The detailed derivations and assumptions are in `MSE_DECOMPOSITION.md` and `QUERY_COST_ANALYSIS.md`. Fourteen independent mathematical/dense tests pass.

## Numerical and table evidence

| Audit | Independently verified scope | Result |
|---|---|---|
| Main checkpoint arrays |50 controlled, initial-validation and precision files; seeds, accepted ranks, production denominators, query ledgers and component reconstruction |PASS; zero unresolved positive-rank C values |
| Dense controlled replay |30 prefixes,120 energy/component comparisons against explicit small dense residuals |PASS; maximum absolute difference1.42×10⁻¹⁴ |
| Primary controlled tables |Six primary curve/effect/cost tables plus504 fixed-basis cap-optimum rows;687,096 quantity comparisons |PASS |
| Existing-cost tables |158 old configurations,86,900 curve rows and3,318 paired comparisons, with discovery versus retrospective scope preserved |PASS |
| Final validation tables |42 configurations,322 stage/budget cases,25,300 per-q rows and156,826 quantity comparisons |PASS |
| Paired resampling reproduction |All four refinement triggers at initial N512 and final N2048, eight matrix-stage-budget cases;200 whole-path resamples each |PASS |
| Refinement selection |Frozen initial-only selection reproduced; all15 archived initial CSV hashes retained |PASS |
| Independent mechanism contrasts |40 fixed matrices on3 U blocks/10 common-S blocks;70 target contrasts and62,190 quantity comparisons |PASS |
| Separate boundary run |2,048 independent new paths at m60 only; all reported1,000-resample intervals, frozen widths, seed separation and dense high-loss replay |PASS |
| Deterministic same-U controls |Two existing false-safe matrices,128 ideal-q points and six dense residual checks; no new sketches |PASS |
| Figures |All five final PNGs viewed;12 source tables/2,587 rows reconciled; PDF/SVG/PNG exports checked |PASS |

Observed main-path ranks are full, with production accounting checked as q+r+ℓ=m. This does not imply population full rank for every coordinate-Rademacher sketch. Stored precision prefixes and shared S across floors are not additional independent paths; the study's compute ledger separates them. Offline matrix/evaluator products are outside production estimator budgets and are recorded separately.

Fast formulas are supported by direct residual checks and saved numerical envelopes. Positive values below their component envelope are treated as unresolved rather than scientifically interpreted; a nearly-coordinate edge review demonstrates why this matters. No main rotated positive-rank C was unresolved. Structural q0 coordinate zeros retain undefined relative ratios. No arbitrary positive MSE floor is used to make ratios or select near-optimal q.

## Final statistical interpretation

The final rotated validation comprises40 designed spectral configurations and280 budget cases on three fresh U blocks. Of these configurations,36 remain at N512 and four are refined to N2048. The two coordinate controls contribute14 cases separately and do not enter prediction accuracy. All280 latest rotated labels are jointly resolved under the specified full-curve/fresh-half diagnostic rule:221 pass and59 fail. The primary and calibrated Haar rules each have two false-safe and zero false-failure cases; this is98.3051% balanced accuracy on this designed grid, not a matrix-population guarantee. Initial common-N and latest targeted-precision results remain distinguishable.

The primary errors are the double-Walsh and Haar d512 matrices with a=2.1, η=.0003 and m128. Actual capped excess is6.1594% and5.9762%, while the frozen ideal-Haar feature is1.4242%. Deterministic ideal deflation using the exact same U gives1.4058% and1.4431%, with ideal optimum q=34 in both cases. Thus even the ideal optimum is above cap32; the ideal cap is nevertheless within5%. This control supports a relative risk-curve distortion explanation for these cases. It does not prove a general ideal-risk lower bound or a uniformly nonnegative range overhead.

The independent common-sketch mechanism contrasts at fixed q=floor(m/4), from η=.00003 to .008, have positive net and basis-change diagnostic intervals in all70 examined (a,U,m) contrasts; three direct coefficient contrasts are negative. The signed basis/net ratios range15.87%–101.06%, with median62.22%. They are reference-dependent ratios of mean contrasts, not a universal variance partition. The separate a1.8,η=.002,m60 run finds6.1786% capped excess, with reoptimized pointwise bootstrap interval5.6725%–6.6891%; the fresh-half frozen-width comparison is6.0229% with interval5.2896%–6.8341%. This is new-sketch evidence for one old matrix at one budget, not added held-out matrix coverage or an all-budget refinement.

The same per-q data are used across budgets, and U/S blocks are intentionally shared across floor contrasts. Full-curve and fresh-half statistics also share outcomes. Reported intervals are pointwise observed-path diagnostics, not simultaneous, sequential, unseen-tail or population certificates. A fresh-half comparator is an unrestricted width selected on the training half, not the unknown population oracle. Targeted precision and post-evaluation deterministic controls do not retroactively become untouched validation.

## Freeze, quarantine and preservation

The primary predictor and trained secondary rules were frozen using the old discovery whitelist. A provisional timing exposure was retained in quarantine, with all10 files hash-verified and excluded from fitting/evaluation. The chronology is explicit: predictor freeze22:41:38 UTC, replacement untouched validation plan22:43:34, parameter-only blind predictions22:45:53, then validation dispatch22:53:52. The namespace replacement did not precede the predictor freeze. Final U/sketch streams are disjoint from the quarantined streams; all294 parameter-only predictions were verified unchanged. Frozen refinement choices use only initial results, and all archived initial CSVs retain their original hashes.

All2,191 protected starter, pilot, V1–V3 and manuscript scientific input paths match their pre-study hashes. The active manuscript and fallback final PDF are preserved. The requested filename variants were unavailable; `MANUSCRIPT_PROVENANCE.json` records the actual fallback and relevant source sections. No TeX/PDF manuscript revision or compilation was performed. `FUTURE_MANUSCRIPT_REVISION_PLAN.md` keeps the existing identity-example antecedent and proposed future scope explicit.

The individual audit JSONs/scripts retain exact source hashes, numerical quantities, seeds and limitations. The aggregate `FINAL_INDEPENDENT_AUDIT.json` inventories those receipts. Source preservation, numerical validation and clean plots do not remove the finite-grid, finite-sketch and correlated-design limits above.
