# Focused literature notes for the report revision

Prepared 2026-10-22. This is a selective primary-source applicability check, not a systematic review or novelty assessment. It supplements the detailed existing audit in results/negative_u_lean_20261021_v1/LITERATURE_AND_POWER.md. The current integrated report's references.bib does not contain the three entries below.

The new U_sep theorem is established by the local sample-variance Markov bound, candidate product-norm Paley-Zygmund argument, independent repetition and union bound. The following papers support discussion of future tighter paired comparisons. Their inequalities have NOT been imported/formalized in the new Lean package.

## Verified sources and useful scope

1. Andreas Maurer and Massimiliano Pontil (2009), "Empirical Bernstein Bounds and Sample Variance Penalization," COLT 2009.
   Primary PDF: https://www.cs.mcgill.ca/~colt2009/papers/012.pdf
   Locations: Theorem4 (PDFp2), Theorem11 (PDFp4).
   Use: bounded independent scalar observations and variance-sensitive upper/lower confidence bounds. Apply to independent disjoint pair contrasts only after a justified population-range normalization.
   Limit:16 base probes supply8 independent disjoint contrasts, not120 independent overlapping pair values. The ordinary unbiased sample variance has the paper's specified normalization.
   At n8, delta=.05, the additive coefficient multiplying the certified range is 7 log40/21 =1.22962648470... before the nonnegative empirical-variance term.

2. Thomas Peel, Sandrine Anthoine and Liva Ralaivola (2010), "Empirical Bernstein Inequalities for U-Statistics," Advances in Neural Information Processing Systems23.
   Official record: https://papers.neurips.cc/paper_files/paper/2010/hash/d6ef5f7fa914c19931a55bb262ec879c-Abstract.html
   Primary PDF: https://papers.neurips.cc/paper/4081-empirical-bernstein-inequalities-for-u-statistics.pdf
   Locations: Theorem3, equations10-13 (PDFpp4-5).
   Use: bounded symmetric kernels applied to iid base observations. This addresses the dependence structure of all-pairs means.
   Limit: the effective count is related to base count/kernel order, not the number of overlapping pair values. Its empirical variance construction is a higher-order U-statistic and requires the stated symmetrization/normalization.
   At base n16, kernel order2, delta=.05, equation12's additive range coefficient is 5 log80/8 =2.73876664667...
   Normalization caution: the existing project audit flags the printed squared-difference normalization in equation10 versus its stated expectation. Reconcile it with the original algebra before adopting it. This note does not assert the paper's concentration conclusion is invalid. Do not turn an unresolved normalization point into a manuscript criticism.

3. Hien D. Nguyen (2019), "Concentration-based confidence intervals for U-statistics," arXiv:1903.01679.
   Primary record: https://arxiv.org/abs/1903.01679
   Primary PDF: https://arxiv.org/pdf/1903.01679
   Locations: Section2.3 (PDFpp9-10); Theorem1, equations20-21 (PDFpp11-12).
   Use: one-sided bounds for bounded symmetric U-statistic kernels; well matched in direction to an upper confidence endpoint.
   Limit: variance-kernel permutation symmetrization is required when the raw squared-difference kernel is not symmetric. Here effective counts are floor(16/2)=8 and floor(16/4)=4. Simultaneous/two-sided use requires the paper's confidence allocation.
   At n16, order2, delta=.05, equation20's additive range coefficient is1.17438186962... before its nonnegative empirical-scale term.
   Bibliography: cite the verified2019 arXiv version; do not invent journal volume/pages/DOI.

## Existing background to retain

Raphael A. Meyer, Cameron Musco, Christopher Musco and David P. Woodruff (2021), "Hutch++: Optimal Stochastic Trace Estimation," SOSA2021.
Primary paper: https://arxiv.org/abs/2010.09649
Locations: Algorithm1, Theorem1 and Section3 in the pinned v5 paper.
Role: stochastic trace estimation, low-rank residual reduction and query budgets. The original PSD fixed-confidence query improvement does not establish this project's checked acceptance endpoint or paid rejection policy. Preserve the existing verified bibliography entry.

Rudelson-Vershynin/Hanson-Wright is optional. It is unnecessary for explaining the proof actually completed here; do not add another uninstantiated method merely to enlarge the bibliography.

## Application bridge required in the report

Let each base observation z_i retain the shared checking information. Define
h(z_i,z_j)=(Xa_i-Xa_j)^2/(2ell_a)-(X0_i-X0_j)^2/(2ell0).
The all-pairs average equals S_a^2/ell_a-S0^2/ell0 and has expectation Delta.

The kernel is order2 as a U-statistic in observations; it is generally degree4 as a polynomial in the underlying Rademacher signs. Do not apply a degree2 fourth-moment constant to it without proof.

A certified population range [L,U] for h can follow from pre-checking certified scalar widths W_a,W_0 (distinct from residual projectors R_b):
L=-W_0^2/(2ell0), U=W_a^2/(2ell_a), B=U-L.
For B>0, normalize by (h-L)/B. Observed sample extrema do not supply those bounds. Same-batch random norm/range information requires additional valid joint control; conditioning on a favorable range event alone does not preserve the imported theorem's assumptions.

For this declared range, L<=0<=U. An unmodified upper endpoint has form hbar+B*c plus a nonnegative empirical-scale term. Since hbar>=L and the three displayed c values exceed1 at the specified sample/confidence counts, the direct substitutions give an endpoint >=L+B=U>=0. This diagnoses these particular formulas/counts; it does not prove useful paired certificates impossible. Reproduce the constants if presenting this diagnostic.

## Suggested integration and bibliography practice

Add a short subsection called, for example, "Relation to empirical Bernstein and U-statistic bounds." Cite sources next to the statements they support. Explain both the possible variance sensitivity and the range/dependence/small-sample limits.

Use only sources actually discussed. Verify titles, authors, version, venue and URLs before writing BibTeX; retain stable local keys and avoid duplicates. Do not describe these literature routes as Lean checked or as already achieving moderate-improvement power. Do not take a minimum of separately calibrated bounds without additional error control.

