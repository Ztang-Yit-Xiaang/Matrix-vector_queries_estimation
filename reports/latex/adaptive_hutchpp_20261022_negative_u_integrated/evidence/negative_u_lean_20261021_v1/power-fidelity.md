# Positive-residual power target and fidelity

Status at statement-writing time: the matrix and transcript results below are proposed; none is yet advertised as checked.

| Mathematical phrase | Proposed Lean representation | Intended fidelity |
|---|---|---|
| Disjoint two-coordinate rank-one blocks and one removed diagonal direction | Explicit `Fin 5` real matrices `A t`, `Q0`, `Qa`, `H0 t`, `Ha t` in `RandNLA.NegativeUPower` | faithful for this declared structural class |
| Actual coordinate-Rademacher scalar observations and variances | Existing `RademacherModel.quadraticForm`, `cubeLaw`; explicit formulas, variances `1+t²`, `t²` proved from them | faithful instance, no supplied variance hypotheses |
| Candidate product squared norm | Existing `NegativeU.candidateProductSq (Ha t) g` | faithful |
| Robust strict negativity on mixed large-block signs | Ordinary `NegativeU.sampleVariance 16`, observable max product, deterministic transcript sufficient-condition theorem for `0<t≤1/100` | faithful deterministic power component; probability law must be proved separately |
| Acceptance probability at least `1−2^-15` | `acceptance_probability_lower` under actual `checkingLaw` on `Fin 16 → SignCube (Fin 5)` | faithful lower-power target; exact equality in the companion remains informal unless separately proved |
| Complete selected-policy MSE upper bound `(t²+2^-15)/140`, ratio at most `211167/1433743360` | Actual selected-estimator squared-error integrals under `selectedFinalLaw`, separate original baseline final law | faithful fixed-class upper-bound target; root's generic fresh-final theorem supplies the construction |

The runtime endpoint does not take `t`, true variance or a norm prior as hidden input. The parameter `t` declares the mathematical power class. No empirical or numerical-execution statement is implied.

Target refinement before endpoint checking: the prose establishes an exact acceptance probability and exact paid-risk formula by also analyzing all-constant big-block transcripts. The proposed formal endpoint module proves only the lower acceptance bound and resulting full-estimator MSE upper bound; these already meet the requested quantified positive-residual power objective. The converse acceptance bridge is explicitly not included in that formal target. This is a reported scope reduction from the stronger initial target, not a claim to have checked equality.

## Compiled scope — October 22, 2026

Both source modules compiled successfully with the pinned Lean toolchain and no proof holes. The separate aggregate skill-checker/axiom audit is recorded by the parent validation, and must pass before assigning its final `LEAN-CHECKED` label.

`NegativeUPower.lean` establishes the actual five-dimensional matrix/basis geometry, original and candidate residuals, both exact quadratic-form variances under the coordinate-sign law, scalar observation formulas, product norm formula, positive candidate variance and the small-residual scalar margin. `NegativeUPowerEndpoint.lean` composes the deterministic mixed-event implication with the actual iid fair-event law and actual independent fresh-final estimator construction.

The public final declaration is `RandNLA.NegativeUPower.useful_positive_residual_class (t : ℝ) (ht : 0<t) (ht1 : t≤1/100)`. It concludes jointly:

- `0 < variance (quadraticForm (Ha t)) (cubeLaw (Fin 5))`;
- `mseDifference (Ha t) (H0 t) 140 158 < 0`;
- `1−(1/2)^15 ≤ checkingLaw.real {w | endpoint t w < 0}`;
- the ratio of the actual selected-estimator squared-error integral under `selectedFinalLaw checkingLaw 140` to the actual unchecked-baseline squared-error integral under `finalProbeLaw (Fin 5) 158` is at most `211167/1433743360`.

The complete selected estimator is also proved unbiased (`complete_selected_policy_mean`), and its squared-error integral is bounded by `(t²+(1/2)^15)/140` (`complete_selected_policy_mse_le`). These are joint-law estimator results, not supplied conditional-MSE or acceptance premises. The result fixes the construction history and includes the declared construction/checking charges through the chosen counts; a randomized basis-generation/retry procedure, history lifting and numerical execution are outside this theorem.

Reproduce the two module builds sequentially from `lean/`:

```text
lake env lean -j1 RandNLA/NegativeUPower.lean -o .lake/build/lib/lean/RandNLA/NegativeUPower.olean
lake env lean -j1 RandNLA/NegativeUPowerEndpoint.lean -o .lake/build/lib/lean/RandNLA/NegativeUPowerEndpoint.olean
```

Saved compiler output: `power-build.log` (only harmless tactic-style warnings) and `power-endpoint-build.log` (empty successful output). Both commands exited zero. Exact acceptance equality and the exact d5 policy MSE formula in the prose remain informal; only the displayed lower/upper bounds are claimed by the formal class theorem.

Final status: **LEAN-CHECKED** for the stated explicit-class lower/upper bounds. All target declarations compile and pass the combined skill and actual-imported axiom audits. The exact acceptance/MSE equality remains informal as recorded above.
