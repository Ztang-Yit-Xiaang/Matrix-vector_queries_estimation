PROVED — LEAN-CHECKED for the fixed frozen finite sign model
Completed October 22, 2026; specification/version directory dated October 21.

U_sep has prior-free coverage at least 1-delta_L-[1-(1-theta)^2/3]^s and
P(U_sep<0 AND Delta>=0) at most the summed allowance. At 16 checks the exact
calibrated coverage lower bound is 0.9534894273614812..., below 0.9535.

The exact-removal example has coverage 1, acceptance 1-2^-15, and complete
paid-policy MSE ratio 79/2293760 to the original 158-probe baseline.
For the explicit 5D class 0<t<=1/100, Lean proves positive residual variance,
Delta<0, acceptance at least 1-2^-15, and complete selected-estimator MSE
ratio at most 211167/1433743360 (~0.000147284). Fallback keeps all costs paid.

OPEN: the new conditional-history/procedure lift; broad residual-class power;
floating-point/QR/oracle-program refinement; repeated/adaptive checks; and
an affordable rescue of the saved development cohort. The stronger exact 5D
acceptance/policy equality and scalar-range alternative remain informal.

PASS: 15 modules and 250 declarations; only the standard axioms
propext, Classical.choice, Quot.sound. All 2,608 protected files are unchanged.
No new stochastic experiment or oracle query was performed.

Read OUTCOME.md for the derivation, exact scope and comparison of endpoints.
VALIDATION.json, PUBLIC_SIGNATURES.txt and signatures-and-axioms.log contain
the actual audit evidence; sources/ holds the exact new Lean source snapshot.
Reproduce from the workspace root:
/tmp/hutchpp-lean-audit-venv/bin/python results/negative_u_lean_20261021_v1/validate.py

Strongest checked result: prior-free fixed-model coverage together with
quantified useful acceptance and fully paid fresh-final MSE improvement on
the two explicitly declared exact-real structural examples/classes.
