# Current interpretation after the notation revision — October 15, 2026

This directory contains dated source records. Their old derivations and empirical numbers remain available for audit; they should not be mistaken for the current presentation of T11–T13.

The compiled manuscript uses one actual-kurtosis parameter for a fixed observation law and invokes known bounds only when needed. It now uses the existing factor 15 in simultaneous Chebyshev, direct Cantelli for the individual squared-deviation component, and per-pair norm-prior variance constant 32. The full earlier confidence section is preserved in `confidence_routes_before_20261015.txt`, including the original 81-based radius, truncation family, and weaker but valid constant 164.

In current notation, dominant rank is $k$, final-probe count is $\ell$, and the risk difference is $\Delta$. Action and allocation indices specialize the same basis/count risk family. The sample-variance decomposition is fully substituted after explaining the general lemma. Paired checking uses an even $s$ queries and $s/2$ disjoint pairs; this statistic remains distinct from the all-pairs sample-variance difference.

None of these changes rewrites historical experiments or establishes practical confidence within the small budget. The component bound does not control the full sample variance. The norm-prior result retains its hypotheses, degree-four scale caveat, joint false-acceptance interpretation, and paid-fallback limitation. Current active proof and teaching notes accompany the revised report outside the dated historical snapshots.
