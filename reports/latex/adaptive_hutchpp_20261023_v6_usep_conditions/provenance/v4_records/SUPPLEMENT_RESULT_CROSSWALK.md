# Technical supplement result crosswalk

Compiled supplement: 33 pages; every page visually reviewed at 150 dpi.

All 17 legacy statements and proofs, and all 10 active Delta/negative-U statements and proofs, match the existing v4 source after removing whitespace. Labels are unchanged. All 114 displayed math blocks in the eight abridged core modules are also unchanged after whitespace normalization; only explanatory prose, repeated figures and an accounting-template algorithm were omitted.

| Stable source label | Supplement result | PDF page |
|---|---:|---:|
| `thm:T1` | 1.1 | 3 |
| `thm:T2` | 1.2 | 3 |
| `thm:T3` | 1.3 | 4 |
| `thm:T4` | 2.1 | 5 |
| `cor:ideal` | 2.2 | 6 |
| `thm:T5` | 3.1 | 6 |
| `thm:T5b` | 3.2 | 7 |
| `thm:T6` | 3.3 | 7 |
| `thm:T7` | 4.1 | 8 |
| `thm:T8` | 4.2 | 9 |
| `thm:T9` | 4.3 | 10 |
| `thm:T10` | 4.4 | 11 |
| `thm:T11` | 5.1 | 12 |
| `thm:T12` | 5.2 | 13 |
| `thm:T13` | 5.3 | 14 |
| `thm:T14` | A.1 | 32 |
| `thm:T15` | A.2 | 32 |
| `lem:delta-mixed-covariance` | 6.1 | 15 |
| `thm:delta-allpairs-envelope` | 6.2 | 16 |
| `lem:delta-norm-certificate` | 6.3 | 16 |
| `thm:delta-observable` | 6.4 | 17 |
| `ex:delta-conservative` | 6.5 | 18 |
| `prop:delta-scalar-range` | 6.6 | 19 |
| `thm:negative-u-coverage` | 8.1 | 22 |
| `ex:negative-u-perfect` | 8.2 | 24 |
| `thm:negative-u-paid-policy` | 8.3 | 25 |
| `thm:negative-u-positive` | 8.4 | 26 |

The floor identity `eq:decomposition` is equation 9.7, PDF page 29. Its complete proof and bounds are retained.

Two existing Delta-note scope proofs have distinct supplement labels: `prop:delta-nesting-obstruction` and `prop:delta-contrast-only`. The rank-one counterexample, ideal-Haar moment calculation and conditional transfer inequality remain in `offline_allocation.tex`. The power exponent is consistently alpha, distinct from candidate index a.

The concise main report presents the research story and empirical summary. The supplement contains the complete mathematics; the existing `sections/` directory retains unabridged source modules and historical figures without compiling them all into either PDF.
