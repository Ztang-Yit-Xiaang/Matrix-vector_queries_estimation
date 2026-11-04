Known-prior Hutch++ matrix-model formalization — 2026-10-21

Public import: RandNLA.MatrixConfidence
Final entry points:
  RandNLA.MatrixCertificate.original_known_norm_certificate
  RandNLA.MatrixCertificate.paid_known_norm_certificate
  RandNLA.MatrixCertificate.known_norm_average_variance

Read ASSUMPTION_REGISTER.json for the exact supplied structural/prior/budget
inputs and the distinct comparison targets. DEPENDENCY_REGISTER.json gives the
acyclic mathematical dependency map. MODULES.json lists the new source modules.
AxiomAudit.lean is generated from named public declarations; the combined
signatures-and-axioms.log includes explicit theorem signatures and structure
constructor signatures exposing every model and budget field. VALIDATION.json
records actual build/audit exits, axioms, source scan and preservation checks.

The finite coordinate-sign product law, matrix quadratic expectation/variance,
sharp constant15 fourth central moment (including zero variance), genuine
nested residual Frobenius contraction, two-observation moments, shared-action
contrast bound, independent-pair average and fresh final-estimator MSE are
proved. The actual average's variance bound is derived, not assumed. The final
certificate signatures have no fourth-moment/coefficient-identity, mean, L2,
independence or variance-envelope input. Intermediate reduction interfaces are
retained for transparency; their premises are discharged by the final module.

Counts and comparators:
  s = 2*n, with n positive.
  c_pre in the report = committedConstruction + normInformation here.
  L_paid = m - committedConstruction - normInformation - 2*n.
  L_original = m - baselineConstruction.
  OriginalComparison uses candidate L_paid versus reference L_original.
  PaidComparison uses L_paid for both already-constructed actions.
Construction is the actual union of committed oracle calls, including cached
products; norm-information calls are charged separately here, without double
counting. Ledger attribution to a real program is a semantic input, not an
execution-refinement theorem. BasisComparison identifies both Delta targets
with differences of actual fresh orthonormal-basis Hutch++ MSEs.

The conclusion is confidence coverage and P(accept AND Delta>0)<=delta under
the frozen checking law. It is not P(harmful|accept)<=delta, useful acceptance,
complete-policy repayment, repeated/multiple-check control, or a completed
measurable random-prehistory/conditional-kernel lifting theorem. The model and
known nonnegative finite scalar prior are fixed before checking.

The constant chain is15 ->8 ->32 ->64/s -> radius8. The factor15 is proved by
an exact Walsh decomposition and finite coefficient bookkeeping. The report's
separate corrected48/-96/+32 trace formula and spectral3+12*kappa^2 refinement
are not independently formalized; they are not needed for this T13 input.

The newer all-pairs/same-batch observable-norm result in
  deliverables/Delta_Upper_Bound_20261021/
is separately versioned, preserved and not imported. Its random same-batch norm
cannot be passed as a fixed known prior in this theorem without another valid
argument. No experiment, bootstrap or matrix-vector oracle query was run.

Reproduce from workspace root with a Python virtual environment:
  python results/matrix_certificate_lean_20261021/validate.py
The script builds RandNLA.MatrixConfidence and the historical RandNLA core,
audits all registered declarations and the three existing probability theorems,
rechecks the historical28 declarations, scans new source for proof holes and
custom-axiom/unsafe shortcuts, and verifies protected source/data hashes.
Use the pinned Lean4.32.0 environment under lean/. No dependencies are updated.
