# Historical confidence wording — October 14, 2026

Current sources: [detailed manuscript](latex/adaptive_hutchpp_20260919/main.tex), [sample-variance proof](../docs/proof_rademacher_sample_variance_confidence.md), and [revision record](../../../archive/revisions/Kurtosis_Revision_20261014/README.md).

The old August progress report exports (`urop_research_progress_report_aug2026.tex`, `.pdf`, `.html`, and their archived Markdown companions), September 17 source packages, recovery snapshots, and original provenance files remain historical artifacts. Their old wording is superseded by this clarification wherever it conflicts:

1. Actual kurtosis is $K=\mu_4/\sigma^4$ for positive variance, and the sample-variance moment formula is an exact equality. Zero variance is handled directly.
2. Known upper bounds enter as explicit inequalities when evaluating particular confidence constructions. Their vacuity is route-specific.
3. The unknown scale cancels in relative Chebyshev. Justified knowledge of kurtosis remains necessary for a computable radius; a sample kurtosis estimate alone is insufficient.
4. A relative radius at least one prevents the finite candidate variance upper bound through the inversion with denominator $1-\varepsilon$. The baseline variance lower bound with denominator $1+\varepsilon$ remains valid.
5. The fixed 164 norm-envelope certificate and the strict 42-observation / 84-probe boundary retain their stated hypotheses and numerical-input interpretation. Neither supplies a general complete-policy safety claim.

This notice changes the interpretation of archived explanations, not historical experiments or measured outcomes.
