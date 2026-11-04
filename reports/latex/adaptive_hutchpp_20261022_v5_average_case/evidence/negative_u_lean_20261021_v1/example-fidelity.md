# Exact example: target and signature fidelity (recorded before proofs)

The existing fixed-model results establish actual coordinate-sign quadratic-form variance and frozen-action fresh-final MSE. They do not establish selected-final policy MSE. Their known-prior models are not used to validate the same-batch endpoint.

| Informal target | Proposed Lean term | Scope before proof |
|---|---|---|
| d=3 A=u u^T+e3 e3^T, Q0=e3, Qa=[e3,u], u=(e1+e2)/sqrt2 | explicit Fin3 matrices and orthonormal-column equalities | faithful exact instance |
| Actual residual projector nesting | `residual_projectors_nested` | faithful exact instance; newly added, build pending |
| H0=u u^T; Ha=0 | residual matrix multiplication equalities | faithful exact instance |
| X0=0 or2 with fair coordinate signs; variance1 | `quadraticForm H0`, actual `cubeLaw (Fin 3)` | faithful exact instance; no assumed moments |
| 16 iid shared checking vectors | `Measure.pi (fun _ : Fin 16 => cubeLaw (Fin 3))` | faithful fixed frozen instance |
| S0²=4k(16-k)/(16*15) | sample variance from actual quadratic observations and count of equal first two signs | faithful exact instance |
| U_sep=-S0²/(40*158), Delta=-1/158 | explicit candidate-zero specialization | faithful exact instance; endpoint bridge named explicitly |
| Every transcript covered; P(U_sep<0)=1-2^-15 | universal pointwise inequality; measure of actual strict event | separate targets; no generic power implication |
| Selected fresh-final policy MSE ratio79/2293760 | product of checking and independent final laws; frozenTraceEstimator policy | proposed new theorem; OPEN until built; root owns generic mixture proof |

Remaining analytic obligations for general U_sep are outside this module. Measurability/integrability on these finite spaces can be derived. Exact reals do not validate executable QR/products/rounding. Query costs are declared m160,c0=2,cpre4,s16 (positive final counts158 and140); attribution to real code is separate. No stochastic experiment is run. No desired moments, coverage or acceptance conclusions will be supplied as hypotheses.
