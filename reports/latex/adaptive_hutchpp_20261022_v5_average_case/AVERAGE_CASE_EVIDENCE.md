# Average-case allocation: evidence and formal scope

Date: 2026-10-22. This companion supports the new average-case section of the concise report. It distinguishes a conditional structural theorem, exact arithmetic on saved decimal outputs, and the unresolved population inference. Existing source results and receipts are preserved in [the evidence package](evidence/allocation_average_case_20261022_v1/README.md); [source metadata](evidence/allocation_average_case_20261022_v1/SOURCE_METADATA.json) records original paths, byte counts and SHA256 hashes.

## Target and matrix-to-scalar application

The report's average objective is normalized before averaging: for nonzero matrices and construction outcomes, write

\[
v_i(q)=\frac{2\|\operatorname{off}(H_{i,q})\|_F^2}{\|A_i\|_F^2},
\qquad J_m(q)=\mathbb E\!\left[\frac{v_i(q)}{m-q-r_{i,q}}\right].
\]

The fresh-final conditional MSE identity is the prerequisite for this interpretation. Every final denominator must be positive and all extra construction or checking must be charged. This is the no-extra-check allocation comparison; it does not omit costs from a checking policy.

`AllocationAverage.lean` takes supplied scalar curves `E i q`. For application to this objective set **`E i q = v_i(q)/2`**: the imported scalar risk is `2 * E i q / (m - c q)`. Under a common deterministic cost schedule, finite weighted averaging then gives the risk of the mean energy. With `r_{i,q}=q` almost surely throughout the declared grid, take `c(q)=2q` and obtain \(J_m(q)=\overline V(q)/(m-2q)\), where \(\overline V(q)\) is mean normalized single-probe variance. If rank varies, the expectation of the risk ratio remains intact; the common-denominator simplification is unavailable.

The finite saved cohort has full recorded ranks at all widths used. That observation does not prove almost-sure full rank for a generator. The scalar formalization does not newly establish the matrix identity, normalization, fresh-final independence, randomized construction, or the transport of finite sums to an arbitrary measurable/infinite generator expectation.

## FORMAL_SCOPE

All names below belong to `RandNLA.AllocationAverage`. The literal Lean parameter `V` in the two-query identities corresponds to the report's \(\overline V\). The preserved [checker receipt](evidence/allocation_average_case_20261022_v1/LEAN_CHECK.json) reports **PASS for 21 declarations, including these seven principal theorems**, with standard axioms only. The actual [Lean source](evidence/allocation_average_case_20261022_v1/AllocationAverage.lean), saved source snapshot and receipt source hash agree. No new Lean build was run for this edition.

| Principal theorem | Exactly what is checked | Required scope and limits |
|---|---|---|
| `meanRisk_eq` | Finite weighted mean of the scalar risks equals scalar risk of the weighted mean energy. | `Population` supplies a finite index type, nonnegative weights and total weight one; one common deterministic denominator is used at each width. The algebraic identity does not enforce a positive budget; physical MSE use requires it. |
| `mean_gain_eq` | Gain of mean energy equals weighted mean gain under the same cost schedule. | The same cost increment is shared across indices. Interpreting gain per additional paid query requires positive cost increments. No individual shape condition is imposed. |
| `mean_global_of_adjacent_margins` | An interior width is a global mean-risk minimum over every stage `0,...,N`. | `0<k<N`; strictly increasing deterministic costs; `c(j)<m` for every `j<=N`; nonincreasing gains of **mean** energy; nonnegative left margin and nonpositive right margin. No shape or sign property is required of each individual scalar curve. The theorem does not establish mean shape for an actual generator. |
| `two_query_margin_left` | The left margin at `k-1`, for energy `V/2` and cost `2q`, equals `[(m-2k)(V(k-1)-V(k))-2V(k)]/4`. | `k>0` is explicit. This is a scalar specialization, not an almost-sure rank theorem. Positive remaining budgets are needed when applying the global minimum result. |
| `two_query_margin_at` | The margin at `k` equals `[(m-2k)(V(k)-V(k+1))-2V(k)]/4`. | Same scalar substitution; it does not prove a capture law, feasibility or a preferred percentage. |
| `uniform_regret_transfer` | Uniform errors `abs(R(a)-observed(a))<=eps` and an observed all-choice gap `eta` imply `R(k)<=R(a)+eta+2eps` for every declared choice. | Applies to any supplied set of scalar policies with `k` in that set. The simultaneous error envelope is an assumption; its probability and numerical radius are not proved. It can be applied to correctly formed rank-aware risks without deterministic-rank or shape assumptions. |
| `relative_near_transfer` | A uniform relative envelope and `ref(k)<=C*ref(a)` imply `(1-eps)R(k)<=C(1+eps)R(a)` for every choice. | `0<=eps<1`, `C>=0`, and the envelope are explicit assumptions. It divides by no risk, so zero risk is permitted. The equivalent factor `C(1+eps)/(1-eps)` is conditional on that envelope; no distribution-shift or confidence guarantee is supplied. |

The formal scalar identities admit arbitrary real input curves; their interpretation as nonnegative normalized matrix risks must be supplied. Endpoint first-crossing results are in the earlier `AllocationShape` module; the new adjacent-margin theorem is specifically interior. There is no end-to-end matrix procedure, generator-level mean-shape theorem, almost-sure-rank theorem, CSV confidence guarantee, or new measurable-expectation formalization here.

## Saved evidence and its population boundary

The unchanged [saved numerical receipt](evidence/allocation_average_case_20261022_v1/SAVED_AVERAGE_AUDIT.json) records exact rational arithmetic on the primary CSV decimals. It is exact for those decimals, not for underlying matrix risks or population expectations. The old full-width curves use 186 held-out matrices at four repeated budgets. All four recorded mean variance curves have no diminishing-gain violations, although individual finite-path curves often violate the condition.

| Budget | Feasible integer widths | Recorded minimizing width | Rounded 24% width | 24% excess above recorded integer minimum | Individual curves with a violation |
|---:|---:|---:|---:|---:|---:|
| 60 | 0–29 | 8 | 14 | 8.5810% | 176/186 |
| 96 | 0–47 | 18 | 23 | 2.1153% | 181/186 |
| 160 | 0–79 | 35 | 38 | 0.2708% | 185/186 |
| 256 | 0–127 | 70 | 61 | 4.8757% | 186/186 |

The adjacent test holds at each recorded minimum and fails at rounded 24% in every budget. Individual-curve violations describe saved finite-path estimates; they do not estimate how many exact construction-expected curves violate shape. Minima were inspected after outcomes and are not independently validated selectors.

Across the separate old 49-fraction aggregate of 744 matrix-budget cases, 17% is the recorded minimum and the 24%-to-minimum ratio is `1.0352324361261984`. Exact comparison of the saved aggregate decimals gives recorded mean at 24% at most `1.03524` times each of the 49 recorded choices. Fractions 11%–24% are all within 5% of the recorded grid minimum. This is a ratio of aggregate normalized means, not an average of casewise ratios and not proof of a universal optimal fraction. Only 1%–49% is feasible in that full-rank comparison; no 50%–99% values are imputed.

The separate fresh 96-matrix study tested only 17%, 24% and thirds. Its primary 17%-versus-24% comparison is inconclusive and supplies neither an all-49-choice validation nor generator-level mean shape. A population regret claim would need a separately justified simultaneous error event for the declared choices, or an appropriate population capture law. Pointwise intervals and exact decimal arithmetic do not supply that step.

### Dated rounding correction

For budget 60 the saved raw ratio is `1.085810081351134`, so the percentage excess is `8.5810081351...%`, which rounds to **8.5810%** at four decimal places. The original `OUTCOME.md` prints 8.5811%; it is preserved unchanged as historical source. This edition corrects only the rounding, not the source result.

## Main-report correspondence

The new material is identified by `main:average-case`, `main:population-objective`, `main:mean-specialization`, `main:mean-marginal`, `main:recorded-average`, and `main:uniform-population`. The matrix target and specialization correspond to the first section above; the mean-marginal result corresponds to the third through fifth FORMAL_SCOPE rows; the all-choice transfer corresponds to `uniform_regret_transfer`. The recorded-average table is supported by the saved numerical receipt and the two byte-preserved primary CSVs under `saved_sources/`, with original paths and hashes in `SOURCE_METADATA.json`.

The supplementary theorem `thm:average-mean-minimum` (section `sec:average-allocation`) gives the mean-shape minimum, with `eq:average-objective` retaining the rank-aware target and `eq:average-full-rank` stating its conditional simplification. Proposition `prop:average-uniform-transfer` gives the additive transfer. The separately checked `relative_near_transfer` remains in the preserved formal source and scope table; it is not an additional theorem inserted into the reader-facing PDF.
