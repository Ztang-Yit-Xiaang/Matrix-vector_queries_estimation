# Companion formal-interface record — v5

This record and its CSV remain outside both the concise report and technical supplement. Former Section 10 is deliberately not compiled. The exact public declaration names, types, assumptions and historical audit scope below are preserved; editorial simplification does not enlarge their scope or constitute a new Lean build. The manuscript presents mathematical proofs and scientific limitations directly.

# Statement / Lean fidelity — notation revision v2, 22 October 2026

The report's mathematical notation is normalized; public Lean identifiers and the exact signature fields in the CSV remain unchanged. Historical spellings are typed correspondences, not additional mathematical quantities: `La,L0` denote final counts, `theta` the norm threshold, and `baselineSampleVariance` the ordinary unbiased checking sample variance. See NOTATION_REGISTER.md.

The CSV retains 30 new-result public types and six separately audited older interfaces. The preserved negative-U audit checked 15 modules / 250 declarations under Lean 4.32.0 and reports only propext, Classical.choice and Quot.sound. This v2 editorial revision does not rerun that build or upgrade its scope. Current source/preservation checks and editorial checks are recorded separately; old PASS receipts remain historical.

| Report claim | Exact public declaration(s) | Checked scope / remaining gap |
|---|---|---|
| Fixed-model coverage and joint false approval | RandNLA.NegativeU.endpointSep_coverage; RandNLA.NegativeU.endpointSep_joint_safety | Fixed finite sign-check law, candidate symmetry, positive counts, fixed tuning; no arbitrary measurable-history lift. |
| Calibrated at least95.3489% coverage | RandNLA.NegativeU.endpointSep_coverage_sixteen; RandNLA.NegativeU.calibration_coverage_interval | Exact rational allowance;95.35% is rounded. |
| Matrix observability and original-baseline risk | RandNLA.NegativeU.residualProduct_from_cached; RandNLA.NegativeU.originalDelta_eq_actual_fresh_mse; RandNLA.NegativeU.original_basis_certificate | Fixed orthonormal/nested matrix wrapper and declared frozen ledger; executable acquisition/counting not verified. |
| Actual selected estimator's mean and MSE | RandNLA.NegativeU.selectedTraceEstimator_mean; RandNLA.NegativeU.selectedTraceEstimator_mse | Finite checking event, fixed bases, common paid count, independent fresh-final sign law. |
| Exact3D coverage and strict acceptance | RandNLA.NegativeUExample.U_sep_coverage_probability; RandNLA.NegativeUExample.U_sep_acceptance_probability | Explicit matrix/transcript model; coverage1 and detection1−2^-15 are separate. |
| Exact3D complete-policy MSE | RandNLA.NegativeUExample.complete_selected_policy_mse; RandNLA.NegativeUExample.U_sep_complete_policy_mse_ratio | Actual selected estimator: MSE1/4587520 and original-baseline ratio79/2293760; no randomized construction/retry theorem. |
| Restrictive positive-residual class | RandNLA.NegativeUPower.acceptance_probability_lower; RandNLA.NegativeUPower.complete_selected_policy_mse_ratio_le; RandNLA.NegativeUPower.useful_positive_residual_class | Explicit5D geometry,0<t≤1/100; lower acceptance and upper MSE bounds only. Stronger exact5D equalities are not claimed formal. |
| All-pairs algebra/expectation | RandNLA.NegativeU.paired_contrast_identity; RandNLA.NegativeU.pairedKernel_mean; RandNLA.NegativeU.sampleVariance_contrast_mean | Overlapping pairs remain dependent; these identities do not prove the full all-pairs endpoint. |
| Older known-prior result | RandNLA.MatrixCertificate.original_known_norm_certificate; RandNLA.MatrixCertificate.paid_known_norm_certificate | Different disjoint-pair endpoint, supplied valid prior and charged positive counts; no new U_sep power or policy conclusion. |
| Older history/procedure implications | RandNLA.HistoryCertificate.original_history_certificate; RandNLA.HistoryCertificate.paid_history_certificate; RandNLA.HistoryCertificate.original_procedure_certificate; RandNLA.HistoryCertificate.paid_procedure_certificate | Explicit measurable model/prior and fresh independent stream assumptions; different endpoint, not a lift of U_old or U_sep. |
| Full mixed-covariance/all-pairs/U_old/scalar-range constructions | No complete public theorem in this package | Complete informal manuscript proofs, separately audited; checked components do not formalize the whole construction. |
| Literature tightening methods | Not imported into current Lean package | Future directions requiring bounded kernels, certified ranges, correct empirical variance/symmetrization and joint error allocation. |
| General history lift, repeated/adaptive selection, moderate power, numerical execution and affordable saved-cohort use | No completed public theorem supplied | Explicitly open. |

Historical v2 receipts: provenance/v2_validation/negative_u_fidelity.json, provenance/v2_validation/delta_fidelity.json and the corresponding preserved evidence packages. Compilation and editorial review are separate from existing kernel checking.

## Average-case scalar result

See AVERAGE_CASE_EVIDENCE.md for the seven principal AllocationAverage theorem interfaces and their finite-weighted/common-cost scope. The existing 36-row CSV is preserved unchanged; the new evidence record is separate. Source hashes match the saved 21-declaration PASS receipt. No new Lean build or generator/CSV confidence result is claimed.
