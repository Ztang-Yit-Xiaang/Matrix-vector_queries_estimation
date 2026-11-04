# Can the failed checking policy be repaired?

The present design has a genuine cost obstruction on the complete development cohort. It is not a detected implementation error, and it does not prove that certified Hutch++ adaptation is impossible in general. Separately, the current norm-based confidence formula is too conservative to accept on the audited PSD grid. Fixing only that conservatism would leave the cost obstruction.

This is a post-hoc algebraic diagnostic of the existing 48 matrices and 3,072 sketch paths. All data remain development evidence. No matrices, seeds, checking observations or final estimates were generated; no matrix-vector queries were performed. The four existing candidates and equal-matrix/equal-path weights are unchanged.

For each fixed candidate width q, all recorded paths have construction cost 2q. Let v0 and va denote the saved offline single-probe variances. The ideal paid mean-risk ratio at checking count s is exactly

`rho_q(s) = [50 * mean(min(v0,va)) / mean(v0)] / (96 - 2q - s)`.

The original sketch has width23, construction cost46 and 50 final probes. This formula changes only the hypothetical checking cost while freezing every saved action. Exact variances are used only in this offline diagnostic; they do not define an observable selector.

| Candidate width | Maximum integer checks permitting strict ideal aggregate improvement |
|---:|---:|
|24|1|
|26|2|
|28|4|
|32|4|

For q28, seven checks still give an ideal ratio1.082737; four give0.992509 and two give0.940272. For q32, four checks give0.987293. The positive gains at four checks are small even with perfect selection. These are not achieved checking-policy results or predictions for independent test matrices.

The current random-norm proof cannot establish95% coverage at seven or fewer checks: the infimum of its proved norm-failure allowance is `(2/3)^s`, and `(2/3)^7 = 0.0585277 > 0.05`, before allocating any Delta-tail error. This is a limit of the proved allowance, not a lower bound on actual failure probability. At least eight checks are needed for a feasible positive allocation under this argument. Thus the counts at which this proof can establish95% and the counts at which even perfect selection can repay costs have no overlap for these four actions on this cohort. Retuning confidence parameters cannot repair that mismatch.

Possible repairs require a changed method: a substantially cheaper valid certificate, useful information from already-paid products with a valid dependence argument, or explicit structural prior assumptions with their acquisition costs. A different proposal or declared target population could also create more headroom. Each is research requiring its own proof, complete-cohort gate and independent frozen evaluation; none is demonstrated by this audit. Larger total budgets would require a new declared comparison rather than holding selected favorable paths fixed.

For immediate accuracy within the recorded study, the unchecked standard allocation already has a conditional mean-MSE ratio0.863890 relative to24%. That bypasses paid certification and does not solve certified adaptive selection. The current evidence supports a scoped negative result and a sharper research target, not an advertised repaired confidence policy.

`BREAK_EVEN.csv` retains the complete four-candidate frontier, including hypothetical counts0/2/4/7/8; `AUDIT.json` records the source fingerprint, weights, assertions and zero new-query count. Reproduce from the workspace root using `q_finding/results_20261019_v1/.venv/bin/python results/checking_repairability_20261021_v1/reproduce.py`. The script reads the preserved source and writes only this versioned directory. A separate read-only agent independently checked the break-even derivation and the no-overlap conclusion. Existing experimental outputs, proof notes and presentations were not modified.
