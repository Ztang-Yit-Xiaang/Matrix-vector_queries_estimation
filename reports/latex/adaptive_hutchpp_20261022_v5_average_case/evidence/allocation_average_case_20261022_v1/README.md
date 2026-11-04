# Average-case allocation result

Start with `OUTCOME.md`: theorem, proof, empirical averages, and unresolved population step. `FIDELITY.md` states the formal boundary.

- `../..//lean/RandNLA/AllocationAverage.lean`: new formal source (also saved as `SOURCE_SNAPSHOT.lean`).
- `LEAN_CHECK.json`: strict checker PASS,21 declarations, seven principal theorems, standard axioms only. `LEAN_CHECK.stderr` is empty.
- `analyze_saved.py`: deterministic exact-rational reanalysis of historical decimal outputs.
- `SAVED_AVERAGE_AUDIT.json`: complete numerical findings and source hashes.
- `VALIDATION.json`: verification and remaining limits.

Reproduce numerical checks from the workspace root:

```sh
q_finding/results_20261019_v1/.venv/bin/python results/allocation_average_case_20261022_v1/analyze_saved.py
```

No new stochastic experiment, bootstrap, matrix-vector query or report/slide revision. The result addresses average-case allocation, not pointwise universal optimality. It proves a conditional finite-weighted theorem and finds descriptive support for mean regularity; it does not prove24% is the best population average.
