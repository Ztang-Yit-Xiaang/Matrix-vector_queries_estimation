# Fidelity and assumption ledger

The formal statements concern finite weighted populations of scalar energy curves and arbitrary scalar risk functions. Their application to actual matrices is conditional, not a new formalized randomized matrix procedure.

| Informal object/claim | Lean encoding | Match |
|---|---|---|
| Arbitrary finite probability population | `Population ι` with `[Fintype ι]`, nonnegative weights summing to1 | faithful finite population; partial relative to an arbitrary measurable generator |
| Average over matrices and construction outcomes | `mean P` | faithful for supplied finite weights; no assertion that saved finite draws equal a generator expectation |
| Normalized residual energy | supplied `E i q` | partial application: the matrix identity and normalization must be supplied |
| Common deterministic charges and positive final budgets | `c`, `hcost`, `hbudget` | faithful; excludes replacing random rank by its mean |
| Averaging commutes with common-denominator risk | `meanRisk_eq` | faithful finite sum identity |
| Average per-query gain equals gain in average energy | `mean_gain_eq` | faithful finite sum identity |
| Mean shape and adjacent signs imply ALL-stage mean minimum | `mean_global_of_adjacent_margins` | faithful; shape is ONLY on `meanEnergy`, never on individual `E i` |
| Full-rank two-query variance-drop conditions | `two_query_margin_left`, `two_query_margin_at` | faithful scalar identities, not an actual-rank theorem |
| Uniform observed/population risk errors imply all-choice additive regret bound | `uniform_regret_transfer` | faithful; uniform event assumed, no probabilistic event bound proved |
| Relative risk envelope transfers an all-choice approximation factor | `relative_near_transfer` | faithful; 0<=eps<1 and C>=0 explicit |
| Historical24% ratio and diminishing mean curves | `analyze_saved.py`, `SAVED_AVERAGE_AUDIT.json` | reproducible exact rational checks on decimal outputs; NOT Lean or population proofs |

No ratio-of-expectations substitution with random costs is used. The common-cost identity holds algebraically even at zero denominators, but the minimizing theorem explicitly enforces positive remaining budgets; application must never use a junk zero-denominator risk. The transfer theorems avoid dividing by risk, so zero risks are permitted. The relative-envelope distortion assumptions are explicit. Boundary optimum cases remain in the previously checked `AllocationShape` first-crossing theorem; the new two-adjacent-sign theorem is intentionally for interior k.
