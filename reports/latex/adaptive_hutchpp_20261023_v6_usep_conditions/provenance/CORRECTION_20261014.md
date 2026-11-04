# Reading historical confidence records — October 14, 2026

Files in this directory are archived source snapshots, preserved with their original hashes. The current manuscript is in `../sections/`; the main source is `../main.tex`. Read `../REVISION_20261014.md` before reusing the archived confidence explanations.

Use actual kurtosis $K=\mu_4/\sigma^4$ in the exact sample-variance equality for positive variance. Known moment inequalities are invoked explicitly only for their numerical confidence construction. In relative Chebyshev, the unknown variance scale cancels; a computable radius still needs justified information about $K$.

In particular, older statements in `proof_rademacher_sample_variance_confidence.md` and `rademacher_sample_variance_confidence_phase1c.md` that a radius above one removes a multiplicative variance lower bound reverse the confidence direction. What fails through that inversion is the finite candidate variance upper bound $S_a^2/(1-\varepsilon)$. The baseline lower bound $S_0^2/(1+\varepsilon)$ remains valid. The current source corrects this language.

The frozen 81-based calculations establish vacuity of those specified bounds, not large exact kurtosis or universal impossibility. The original 164 structural certificate still requires its stated norm envelope, nesting, fresh independent probe pairs, positive paid denominators, and joint false-acceptance interpretation. Historical data, proofs of unchanged results, and original grids are not silently rewritten.
