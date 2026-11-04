# Why the spectral floor changes MSE-optimal Hutch++ allocation

Phase4 · 19 October2026 · standalone mechanism investigation

**Execution status: the focused experiments, independent validation and targeted refinements are complete.** No manuscript, historical experiment, original seed or figure has been modified. Completed checkpoints, frozen decisions, uncertainty and independent audits are preserved separately.

## Main answer

The floor is not simply an irreducible Frobenius-noise level. The identity component has zero coordinate-Rademacher variance before projection, but a noncoordinate deflation projector can create off-diagonal variance. Its contribution interacts with the power residual through a nonnegative PSD cross term. Simultaneously, addingηS to the sketch changes which subspace AηS captures. Both effects reshape the **whole** expected-risk curve; the shrinking final-probe denominator determines whether additional deflation is worthwhile.

The controlled calculations and new-seed checks show that neither a floor-only explanation nor a capture-only explanation suffices. A frozen ideal-Haar, diagonal-corrected spectral diagnostic reaches98.31% balanced accuracy on the final280 held-out budget cases, versus79.53% for the floor-only baseline. It still makes two false-safe errors, both on the same spectral/budget combination under different rotations. It is a useful explanatory diagnostic, not a safe certificate. A spectral-only statement cannot extend to arbitrary orientations because coordinate-aligned matrices have structural q0 risk0 with the same eigenvalues.

The target throughout is near-optimal **existence inside a cap**, not q*≤m/4, a deployable allocation rule, or a universal bound.

## 1. Objective, source audit and experimental separation

For each fixed matrix and attempted width q, every saved path uses accepted rank r_q andℓ=m−q−r_q>0. The curve is

\[
R_{A,m}(q)=\mathbb E_S\frac{2E_R(Q_q)}{m-q-r_q},\qquad
E_R(Q)=\|\operatorname{off}(PAP)\|_F^2.
\]

We average risk over S before selecting a fixed width. Final independent coordinate-Rademacher probes are integrated out exactly. The capped excess is Δ25=min_(q≤floor(m/4))R(q)/min_qR(q)−1 when the reference is positive; structural zero controls retain absolute comparisons and undefined relative excess. There is no absolute MSE floor.

The previous V3 report/checkpoints were verified rather than assumed:92 new matrices/644 budget cases, with18 new matrices at each ofη.005/.02 all meeting its estimated5%-near-optimal criterion. Low positive floors have verified failures, including a1.8,η.001,m96 refined to5.625% and an unshifted a2.5,m256 loss185.65%. V4 exports86,900 old per-q rows and3,318 exact cost comparisons from158 latest old matrices, labeled30 discovery versus128 retrospective matrices. They are not new validation.

The requested `(1)` and earlier `(2)(1)` manuscript filenames were not present in the accessible workspace. The actual consulted30-page manuscript is `UROP_Final_Deliverables_20260924/report_v5/Final_Detailed_Report.pdf`, identical to the active TeX build, SHA256`8ecddff8ab64654a4c38ada02100ca6e7dfa8a0aa2ebe996857d08a57d878d0f`. It already contains exact risks, rank-aware costs, marginal criteria and an identity-deflation example. This phase organizes and tests their implications; it does not claim those existing foundations as new results.

New design:

| Role | Matrix settings and dependence | Paths and budgets |
|---|---|---|
| Controlled mechanisms | d512, one preserved double-Walsh U; a=.5/1.2/1.8/2.5; nine floors0/1e−6/1e−4/.001/.0015/.002/.003/.005/.02 |256 new common-S paths per exponent;36 settings,9,216 matrix/path evaluations,1,024 distinct common-S draws |
| Independent validation | New a=.65/1/1.5/2.1 and floors3e−5/3e−4/.0025/.008; d512 double-Walsh and Haar, plus selected d2048 double-Walsh |40 rotated matrices, three new U blocks, ten S blocks; initially512 paths each |
| Orientation controls | Two coordinate-aligned versions of held-out spectra |32 paths each; structural q0 zeros, separate from relative-loss accuracy |

All seven budgets60/96/128/160/192/208/256 reuse nested q0..127 curves. Fixed finite full-rank spectra use the complete fixed domain2q<m; numerical ranks remain in the denominator. A few observed rank rejections would not justify making a width feasible when positive-probability full-rank sketches at that width have no remaining probes. This fixed-domain requirement differs from the separate analytic low-rank control in prior work.

No new d8192 sweep was added: existing endpoint results provide retrospective context. This is targeted mechanism work, not another full-factorial population survey.

## 2. Exact mathematical mechanism

Let Aη=ηI+(1−η)B, W=QQᵀ, h=diag(W), P=I−W and K=PBP. Then

\[
\boxed{E_\eta(Q)=\eta^2D+(1-\eta)^2T+2\eta(1-\eta)C,}
\quad D=\sum_i h_i(1-h_i),\quad
T=\|\operatorname{off}(K)\|_F^2,\quad
C=\sum_i h_iK_{ii}.
\]

The C identity follows from PK=K. Consequently0≤C≤D for the normalized0≼B≼I power component. General signed components can have negative C; PSD of the final A alone is insufficient to impose that sign on an indefinite B. All three terms are retained in calculations.

D is a coordinate-leakage quantity, bounded by r(1−r/d). It vanishes for a coordinate projector and at q0. A delocalized low-width projector has D close to this upper bound, so its floor contribution can grow roughly asη²q. Gaussian residual energy instead includesη²(d−r); replacing the Rademacher objective with that Frobenius quantity misses this distinction.

At fixed Q the floor response is a convex quadratic, with curvature D+T−2C≥0. It need not be increasing: the factor(1−η)² reduces the power contribution. Changingη also changes Qη=orth(AηS), outside that fixed-Q identity. `MSE_DECOMPOSITION.md` gives proofs, signed/PSD counterexamples, identity controls and the ideal-Haar fourth-moment calculation.

## 3. Direct floor versus changed capture: measured effects

For matched S at a1.8,m96,q24, changingη0→.005 gives:

| Quantity | MSE |
|---|---:|
| Reference A0 at Q0 |8.0754270e−6 |
| Target A.005 at fixed Q0 |3.3857915e−5 |
| Target A.005 at recomputed Q.005 |9.9740511e−5 |
| Direct coefficient contrast |+2.5782488e−5 |
| Basis contrast at target coefficients |+6.5882596e−5 |

The contrasts add exactly to+9.1665084e−5. The basis accounts for71.87% of this particular fixed-q net change, with referenceη0. Across28 controlled(a,m) pairs at q=floor(m/4), η0→.005, the signed basis shares range12.28%–111.05% (median54.80%). These are reference/order-dependent contrasts, not a universal variance partition. At a.5,m60,q15 the direct contrast is negative(−1.91215e−4), offset by+1.92163e−3 from basis change. Thus even within the measured power family a blanket monotonic direct-floor claim fails.

At a1.8,q24, D changes little(22.7962→22.8349), but the unweighted T increases from1.93810e−4 to1.72408e−3 and C from.005106 to.011660. The full B-residual Frobenius energy also increases(2.17812e−4→1.85411e−3), so this is not merely a diagonal redistribution: the recomputed basis leaves more power-component energy. Atη.005 the actual energy shares are71.31% power,4.85% cross and23.85% floor. The direct floor term alone does not explain the absolute risk increase.

Absolute risk and cap adequacy move differently. At a1.8,m96 the actual quarter-cap loss is50.44% atη0,5.985% at.001,2.134% at.0015 and0 at.003/.005/.02. Holding the entire reference-η0 basis path fixed would instead give17.81% at.001 and7.03% at.0015. Basis changes therefore affect the cap ratio, not just a vertical risk scale. Conversely, atη.005 the reference-basis optimum is q19 and the actual-basis optimum q22: capture changes do not always move the optimum in the same direction.

Reoptimizing q requires a third term. For the same a1.8,m96, η0→.005 comparison, the reference optimum q35 changes to q22. Direct change at q35 is+6.65460e−5, basis change at q35 is+8.23969e−5, and allocation on the target curve contributes−5.60677e−5. Their sum matches the optimized-risk change. Treating this entire change as a basis effect would be incorrect.

These are N256 controlled sample means, with paired MCSEs and separate first-half-selected/fresh-half checks in the tables. They are not claims that every selected integer optimum is population-resolved. Figures1–2 and `mechanism_analysis/` give complete curves, reconstruction errors and both reference floors.

Nested observed-path checks at N64/128/256 give median zero and maximum two-column q* movement from128→256. Two point-estimate5% labels switch, including a1.8,η.002,m60(4.12%→6.25%) and a1.2,η.001,m128(5.24%→4.96%). Thus no precise transition boundary is assigned from N256 alone. Among sample-selected capped/global risks at N256, maximum relative MCSE is1.646%, maximum top-three-path contribution2.708%, and maximum single-path contribution1.331%. There is no severe observed tail concentration at those selections, but this cannot rule out unobserved rare events. A separate focused check of the newη.002 boundary is recorded in the final stability section.

## 4. Why sketching beyond m/4 can pay

If the relevant ranks are deterministically full and energies positive, larger width q2 helps iff

\[
\frac{\bar E(q_2)}{\bar E(q_1)}<\frac{m-2q_2}{m-2q_1}.
\]

All observed controlled ranks are full; this factorization is exact for those completed finite samples. It does not assert full rank on every possible coordinate-sign sketch. The implementation always uses actual denominators, and the following additive identity needs no deterministic-rank assumption:

\[
R_2-R_1=\mathbb E\frac{2(E_2-E_1)}{\ell_2}
+\mathbb E\!\left[2E_1\left(\frac1{\ell_2}-\frac1{\ell_1}\right)\right].
\]

For a1.8,m96, compare the best capped width with the best width strictly outside the cap:

| η | q1→q2 | Energy ratio | Probe ratio | Energy contribution | Probe penalty | Net MSE change |
|---:|---:|---:|---:|---:|---:|---:|
|0 |24→35 |.3601 |.5417 |−9.54049e−6 |+6.83305e−6 |−2.70744e−6 |
|.001 |24→28 |.7863 |.8333 |−4.67988e−6 |+3.64943e−6 |−1.03045e−6 |
|.0015 |24→27 |.8567 |.8750 |−4.17859e−6 |+3.64536e−6 |−5.33237e−7 |
|.003 |24→25 |.9651 |.9583 |−1.91703e−6 |+2.29064e−6 |+3.73602e−7 |
|.005 |22→25 |.9139 |.8846 |−9.56124e−6 |+1.28143e−5 |+3.25310e−6 |

The last two outside candidates lose. Atη.005, the power-component risk change still favors larger q(−3.28284e−6), but cross(+9.41442e−7) and floor(+5.59449e−6) contributions reverse the total. This component split and the energy/probe split are two different exact partitions of the same difference; they must not be added together.

For a2.5,η1e−4, increasing budget changes quarter-cap losses58.02%→19.42%→6.21%→.86%→0 at m60/96/128/160/192. At m160 q*=42 still exceeds cap40, although the cap is already within5%. No single discontinuous critical floor or universal monotonic transition is inferred. Figure5 includes the complete seven-budget trajectory.

## 5. An interpretable spectral diagnostic, and its limitations

For0<η<1, the local crossing index i_floor=((1−η)/η)^(1/a) does not include the entire residual spectrum or probe cost. It can exceed d; η0 has no finite crossing index. In old discovery data atη1e−4,m96, a.5 has i_floor/m≈1.04million and cap loss0, whereas a2.5 has ratio.415 and loss19.37%. A crossing ratio alone cannot impose a simple increasing failure boundary across exponents. Stable/effective ranks and matrix-only tail-energy scalars are constant along a fixed matrix's budget trajectory, so alone they cannot explain its observed success/failure reversals; combining them with budget could still be useful, but is not a newly validated model here.

For **ideal top-eigenvector deflation averaged over Haar U**, exact spherical moments give

\[
E_H(q)=\frac{d\sum_{i>q}\lambda_i^2-(\sum_{i>q}\lambda_i)^2}{d+2}.
\]

This retains both squared tail mass and the Rademacher diagonal correction. We form G(q)=2E_H(q)/(m−2q) and J_H=min_(q≤m/4)G/min_qG−1. The frozen primary rule predicts failure iff J_H>.05. It is spectrum-dependent offline information, not an efficiently observable oracle feature or actual randomized-range risk. It is not a proved lower bound, including on double-Walsh matrices.

Its mechanism is explicit. With b1=Σ_(i>q)i^(−a), b2=Σ_(i>q)i^(−2a), this ideal model gives

\[
E_H(q)=\frac{\eta^2q(d-q)+(1-\eta)^2(db_2-b_1^2)+2\eta(1-\eta)qb_1}{d+2}.
\]

Floor, decay and dimension enter different terms, and budget then enters through m−2q. A single crossing index discards these two tail moments and the sampling penalty. This identity motivates the surrogate; it does not assume that the actual randomized basis is an eigenvector basis.

Discovery used only30 old d512/double-Walsh/rep0 matrices (210cases;208 jointly resolved). Natural J_H>.05 made one false-safe and one false-failure there,98.85% balanced accuracy **in-sample**. The false-safe a2.5,η1e−4,m128 has J_H=0 but actual loss5.848%, corroborated at5.739% on fresh-half fixed widths. Ideal deflation omits range-capture overhead. The false-failure a1.2,η.001,m160 has J_H6.329% versus actual4.726%. These errors are preserved.

Secondary thresholds and eta/a/m-only baselines were frozen separately. All budgets of a matrix stay together in grouped cross-validation; no held-out outcomes select a model. A raw Frobenius-tail proxy is retained as a control. `FROZEN_PREDICTOR.json` and all294 parameter-only predictions are immutable.

Feature access matters. Dimension, committed widths and remaining budget are known in an application; D is cheaply computable from an existing basis's row leverages. The exact spectrum,η/a generative parameters, B-residual energy, C and J_H are offline evaluator information here. They are not automatically available cheaply through an arbitrary matrix-vector oracle. This diagnostic does not provide an online certificate or choose q inside a cap.

## 6. Independent validation and stability

The direct/basis mechanism reproduces on the untouched validation matrices. Using the initial N512 paths only, compareη3e−5→.008 at q=floor(m/4) in ten new(a,U) blocks and seven budgets: all70 basis contrasts are positive, and all70 total fixed-q changes have paired normal intervals above0. Three direct contrasts are negative. Signed basis/net shares range15.87%–101.06% (median62.22%). These are matched-path checks on three independently seeded U blocks, not70 independent orientation draws or universal shares. `independent_mechanism_analysis/` saves complete component curves and exact additive reconstructions. Thus the conclusion that floor changes capture as well as coefficients is not confined to the original double-Walsh seed.

The targeted boundary check resolves the new a1.8,η.002,m60 comparison as a failure in its observed-path diagnostics. A separate namespace generated2,048 entirely new paths over the complete m60 domain q0..29. The new mean curve selects capped q15 and unrestricted q18, giving6.179% excess (reoptimized paired-bootstrap interval5.673–6.689%). The old N256 widths15/18, frozen before this run, give6.179% on all new paths (5.696–6.703%). First1024-selected widths evaluated on the second1024 give6.023% (5.290–6.834%). Mean energy falls24.66% while probe capacity falls20%(30→24); the energy contribution−3.21287e−5 and probe penalty+2.60623e−5 reconstruct the MSE gain. The sample smallest5%-near-optimal width is16, distinct from q*=18 and cap15; the prespecified25% cap remains a failure. Thus the earlier N128 point estimate below5% was not a reliable boundary label. This one same-matrix refinement adds no matrix coverage, does not validate other budgets, and does not enter held-out predictor metrics. The bootstrap is not a guarantee against unseen rare events.

The initial common-N512 validation has277 jointly resolved cases and three uncertain cases; the primary rule makes one false-safe error and no false-failure errors there (99.11% balanced accuracy). The frozen priority/diversity rule selects exactly four d512 matrices: that error and the three uncertain cases. Each adds1,536 independent paths to its preserved512 prefix, reaching N2048. Initial CSVs remain verbatim in `validation_initial_analysis/`; combined stage tables preserve both levels. Latest coverage is still40 rotated matrices/280 budget cases, not additional matrices created by refinement.

All280 latest cases are jointly resolved under the prespecified full-curve/fresh-half diagnostic rule:221 pass and59 fail. These labels are Monte Carlo findings under that protocol, not mathematical population-risk certification.

At the independently testedη.008 floor, all ten fixed rotated configurations pass at all seven budgets; worst estimated loss is.224%. Atη.0025, two of70 budget cases fail (both a1.5,m60), whileη.0003 and3e−5 have22 and35 failures. This supports a broader positive **tested-grid** regime while retaining explicit exponent/budget exceptions; it does not identify a universal critical floor or continuous parameter boundary.

| Frozen diagnostic | False safe | False failure | Accuracy | Balanced accuracy |
|---|---:|---:|---:|---:|
| Ideal-Haar J_H>.05, primary |2 |0 |99.29% |98.31% |
| Discovery-calibrated J_H threshold |2 |0 |99.29% |98.31% |
| Discovery-tuned Frobenius proxy |9 |6 |94.64% |91.02% |
| Floor only |2 |83 |69.64% |79.53% |
| Exponent only |0 |81 |71.07% |81.67% |
| Budget only |28 |89 |58.21% |56.14% |

The two primary false-safe cases have a2.1,η.0003,m128,d512. Double-Walsh gives6.159% loss (5.911–6.407%), while Haar gives5.976% (5.726–6.206%); both were predicted safe by J_H=1.424%. Their fresh-half frozen-width losses are6.039% and6.231%. Capped q is32, actual q* is38/37, and sample q5% is33 in both. Actual capped/oracle MSEs are9.36807e−7/8.82453e−7 and9.33056e−7/8.80439e−7. The analogous d2048 double-Walsh case passes at2.495% loss(q*=36,q5%=31), with J_H2.019%. Dimension and basis capture remain relevant; no spectral-floor scalar alone supplies a certificate.

A deterministic **same-U ideal-basis control** isolates the missing mechanism in these errors. With the exact frozen eigenvectors rather than Haar averaging, ideal top-eigenvector deflation gives cap losses1.406% double-Walsh and1.443% Haar, with ideal q*=34 in both. Thus orientation averaging is only a small part of the gap here. The observed actual/ideal-fixed-U risk factor falls from4.156 at q32 to3.825 at q38 for double-Walsh, and4.137→3.880 at q37 for Haar. Additional sketching reduces the distortion caused by the actual range basis; that change raises actual capped excess above5% despite the ideal curve's near-optimal-cap conclusion. The ideal optimum itself already exceeds the cap, illustrating again why near-optimal existence differs from q*≤m/4. Actual energy falls23.46%/20.38%, exceeding probe losses18.75%/15.625%. This is measured subspace/diagonal geometry, not an eigenvalue-tail substitution for the objective. Top eigenvectors are not proved to minimize arbitrary coordinate-Rademacher off-diagonal risk, and these observed factors are not asserted to be universally≥1. `deterministic_ideal_controls/` contains complete q0..63 curves, witnesses and six dense residual checks. It uses no new sketch paths or matrices;1,024 extra offline A-column checks and.527s are separately recorded outside the stochastic curve ledger.

The other two selected triggers, a1.5,η.0025,m60, resolve as failures under both rotations:6.182% double-Walsh and5.830% Haar. They were correctly predicted failures(J_H11.977%). Across the28 refined budget rows,19 q* values stay unchanged and the maximum movement is one column. Earlier full-curve widths frozen before refinement confirm all four trigger failures on the1,536 independently added paths using positive5%-margin intervals. One comparator selected from an older first-half Haar sample remains threshold-uncertain on those added paths; the claim does not extend to every historical width choice.

Classification accuracy does not imply accurate loss magnitude. Across all280 latest positive-reference point estimates, raw J_H has MAE1.834 and RMSE5.256 **percentage points**; the Frobenius proxy has4.045/9.463. At d2048,a2.1,η.0003,m60, actual loss20.494% versus J_H58.952% differs by38.458points, although both indicate failure. No continuous calibration was fit after validation. Per-orientation/dimension/budget metrics and every error are saved; these designed-grid counts involve three U blocks and ten dependent S blocks, not280 independent population samples.

The two coordinate controls both have structural q0 MSE0, with undefined relative loss. One has exactly the same d512,a2.1,η.0003 spectrum as the rotated false-safe cases. This demonstrates the orientation scope limitation directly; it is kept outside classification accuracy rather than assigned a fabricated relative ratio. Among the two delocalized orientation types, the named false-safe persists under both, so it cannot be dismissed as one fortunate or unfortunate rotation.

## 7. Reliability, execution and provenance

The preserved exact-risk evaluator is reused. New decomposition arrays are checked against separately evaluated actual-A energies, not defined by their own polynomial. Controlled checkpoints pass9,216 path checks,72 preserved-core replays and120 explicit dense quantity comparisons on30 representative d512 prefixes. Maximum polynomial-versus-actual discrepancy is2.45e−14 absolute. All stored positive-rank C values in the controlled main sample exceed their arithmetic uncertainty envelope. Near-coordinate edge tests retain unresolved numerical status rather than silently clipping a substantial error.

Controlled table audits independently reconstruct687,096 numeric values,504 counterfactual optimum rows, all width selections, two-/three-term identities and full/fresh-half comparisons. Numerical rank, exact-zero controls, nested prefixes, matrix identities and canonical seed reproduction have explicit tests. Tiny energies use verified fallback calculations; offline A/B diagnostic products are recorded separately from the production q+r+ell=m ledger.

Pointwise paired normal or bootstrap diagnostics quantify observed-sketch variation. They do not provide simultaneous/sequential coverage, eliminate same-sample optimum optimism, or detect unseen capture failures. Fresh-half and added-path comparisons hold widths fixed from earlier samples, but their reference is a selected allocation, not the unknown population oracle. U blocks, S blocks, floor settings and repeated budgets are distinct dependence units; no binomial matrix-population confidence claim is made.

A timing prototype touched two provisional held-out operators (four paths each) before any mean risks or cap outcomes were inspected. Those files remain quarantined and excluded. The predictor was frozen22:41:38 UTC using old discovery matrices; replacement untouched U/S namespaces were frozen22:43:34, then blind parameter-only predictions22:45:53, before validation dispatch. All final seeds and IDs are disjoint from quarantine, independently audited. No contaminated operator is relabeled as an untouched test matrix.

All four compute phases completed locally with at most four workers and configured single-thread numerical libraries; this was not an MSI login-node job. Phase times were402.84s controlled,1,126.61s initial validation,43.86s focused boundary and243.25s selected precision:30.28minutes summed compute-phase elapsed time, with35.04minutes from first phase start to last phase end. Peak measured worker RSS was414.8MiB. Configured limits are recorded separately from measured thread counts; Apple Accelerate is not fully reported by threadpoolctl.

The final ledger records37,952 new matrix/path evaluations:35,904 complete seven-budget curves plus2,048 m60-only boundary curves. There are40,000 stored rows, including2,048 copied precision-prefix rows,14,400 distinct common-S draws and51 research NPZ files. The78 fixed settings comprise36 controlled settings (including existing matrices at new sketch paths),40 new rotated matrices and two coordinate controls; the boundary repeats one existing matrix. These are not78 independent orientation draws. Benchmarks, quarantined operators, tests and replays are excluded from research counts. `ORACLE_QUERY_COUNTS.csv` separately records offline construction/evaluation products.

All122 recorded automated tests pass (54 preserved and68 new), alongside independent dense, seed, query, reconstruction, statistics and figure-source checks. The final held-out table audit reconstructs156,826 values over322 stage-case rows and25,300 per-q rows. All51 research checkpoints are verified in their proper scopes; the short boundary is never substituted for an all-budget curve. All2,191 protected manuscript/starter/V1–V3 scientific files remain unchanged. `COMPUTE_LEDGER.json`, `audit/` and `FINAL_VERIFICATION.json` provide receipts; no research job remains running.

## 8. What to investigate theoretically next

The strongest mechanism is the joint effect of coordinate leakage, changed range capture and residual-probe capacity. A promising next question is whether relative risk-curve distortion from the ideal-Haar feature can be controlled under explicit power-spectrum, dimension/budget and delocalized-orientation assumptions. This is more precise than asserting positivity or a crossing index suffices.

No theorem on a continuous spectral parameter box, universal quarter cap, cheap online diagnostic, Gaussian-sketch extension or rare-event population convergence is established. `NEXT_THEORETICAL_QUESTION.md` states the proposed problem and a conditional transfer inequality, without assuming its missing distortion bound. `FUTURE_MANUSCRIPT_REVISION_PLAN.md` maps a later revision to existing sections and notation. The manuscript itself remains untouched.

The five figures, editable vector exports, complete panel data and captions are in `figures/`. `README.md`, `EXECUTION.md` and `ANALYSIS_API.md` give the reproduction path and source roles.
