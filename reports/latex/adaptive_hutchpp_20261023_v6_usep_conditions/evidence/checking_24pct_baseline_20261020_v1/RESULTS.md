# Checking a one-direction extension of the 24% rule

The matched experiment found no benefit from checking the extra direction in this tested setting. Plain 24% had the lowest recorded conditional MSE on all 600 sketch paths. Checking always returned to that same basis after spending18 additional queries, increasing its MSE by27.27%. These results concern three fixed synthetic step matrices, not a general guarantee.

## Frozen setup

- Dimension $d=500$; signal ranks $5,15,30$; one frozen Haar-oriented matrix per rank; spectral floor $\eta=10^{-6}$. There are200 frozen nested-sign-sketch paths per matrix,600 paths total. These are not 600 independently drawn matrices.
- Total budget $m=160$. The fixed rule uses $q=\lfloor0.24m+0.5\rfloor=38$; the candidate uses $q=39$; standard uses $q=\lfloor m/3\rfloor=53$. Actual accepted ranks equal attempted widths for every recorded path. The rule concerns sketch queries q; basis-evaluation queries r are charged separately.
-16 independent common Rademacher checking probes per decision,200 checking repetitions per path,120,000 repetitions overall. The same pre-existing checking seed contract is replayed for the newly constructed actions; it is not an independent replication of the random seeds. Final probes are separate, with their exact conditional MSE integrated analytically.
- Unchanged ordinary-sample-variance factor-two guard, with epsilon1/3. Accept the extension only if its variance estimate is at most half the baseline estimate. Otherwise use the paid fallback. This is a heuristic, not the Cantelli confidence theorem. No outcome-dependent retuning or exclusions.

## Results relative to the same-path unchecked 24% rule

| Method | Sketch q | Construction queries q+r | Checking queries | Final probes | Median MSE ratio | Paths worse than plain 24% |
|---|---:|---:|---:|---:|---:|---:|
| Plain 24% |38|76|0|84|1.000000|0/600|
|24% plus checking an extension|38 or39|78|16|66|1.272727|600/600|
| Standard Hutch++|53|106|0|54|2.099944|600/600|

Each path's ratio divides its exact conditional final MSE by that path's unchecked 24% MSE. For the checking policy, the numerator averages selected-action risk over the200 checking repetitions. The displayed bar is the median of these600 pathwise ratios, not a ratio of pooled MSEs. The empirical distributions are tightly concentrated: standard p10/p90=2.099321/2.100431; checked p10/p90=1.272727/1.272727 up to roundoff. The full ECDF and its1200-row source are preserved in figures/. Because it is almost two vertical lines, the talk uses the simpler prespecified median summaries in a three-method bar chart. No cases or outcomes were removed to make that display.

No extension was accepted:119,991 repetitions abstained and 9 rejected the extension. All120000 retained the baseline basis. Its final-probe capacity is reduced84→66 by two extra construction queries plus16 checking queries, so the exact paid-fallback multiplier is84/66=1.272727. The extension's single-probe variance was also slightly higher on every recorded path. Even ideal selection between these two already-paid actions would therefore return the baseline and could not recover the cost in this set.

## What this establishes

The new experiment connects the allocation and checking questions: a strong fixed allocation does not imply that spending queries to check one more direction will improve the complete estimator. In this particular regime, keeping the fixed 24% allocation is best among the three tested methods. This does not show that checking is always harmful, that24% is universally optimal, or that the confidence theorem was tested.

The previous0.0363aggregate and575/600 harm figure used a different baseline q=k, so neither is reused here. The new study uses q38 for all three matrices; it never feeds the true signal rank into the controller. The separate held-out result (539/744 fixed-rule wins across186 matrices) remains a different experiment.

## Scope and uncertainty

Only $m=160$, $\eta=10^{-6}$, this factor-two guard, these three fixed orientations and q38→39 were tested. This is a matched continuation using the original600 frozen sketch paths and checking seed tuples, not a new matrix-family validation. Finite sampling cannot rule out rarer range-capture failures or prove population expected-MSE ordering. Exact final-probe integration removes final-sampling Monte Carlo noise, not range-sketch or checking variability.

For provenance only, the equal-rank average of within-rank ratios of mean risks is2.0998837606 for standard and1.2727272727 for checked24. Their conditional paired, within-rank path-bootstrap95% intervals are[2.0998635244,2.0999041989] and[1.2727272727,1.2727272727]. These describe this fixed simulated setting and are not online confidence certificates or population guarantees. The checking ratio is effectively deterministic here because every repetition falls back with the same probe count.

## Reproduction and validation

FROZEN_CONFIG.json and frozen_basis_paths.csv were saved before production. run_experiment.py is the initial implementation and run/ preserves its outputs. run_verified.py changes only unused basis-buffer initialization to zeros and runs with invalid/overflow/division exceptions enabled. Its full output is bitwise identical to the original, without the original low-level floating-point flags; run_verified/ is the canonical source. VALIDATION.json and AUDIT.md document four independent tests, all 600 query ledgers, independent risk reconstruction from all120,000 saved decisions, source hashes and numerical replication. No historical report, results or presentation was overwritten.

Use the existing numerical virtual environment and one BLAS thread. For an additional reproduction, change only the output directory rather than overwriting a saved run. plot_results.py reads saved outputs and never runs the experiment.
