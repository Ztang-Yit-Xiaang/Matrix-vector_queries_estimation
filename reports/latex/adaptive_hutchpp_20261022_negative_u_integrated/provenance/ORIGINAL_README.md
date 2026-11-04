# Adaptive Hutch++ — illustrated journal revision

Started September 19; the structural revision was completed September 30, 2026. Open **main.tex**, or upload the accompanying ZIP to Overleaf and select main.tex. The source package remains authoritative; a local QA PDF is present after the latest compile.

The later October 16 cost-figure revision replaces the paid-oracle label by “Ideal selection (true risks)” and defines the ECDF axes and per-path mean paid-risk ratio. See `COST_FIGURE_EXPLANATION_20261016.md`.

The later October 16 layout/caption revision arranges Figure 4 notes in two columns and makes Figure 3 panels (a) and (b) explicit about conditional MSE, allocations, gated Ritz spectra and descriptive path selection. See `FIGURE_LAYOUT_CAPTIONS_20261016.md`.

The October 16 Figure 4 clarification identifies the common candidate and baseline, explains sample variance and both median-of-means variants, labels the plotted percentages as decision rates, and defines the 0.5% ceiling and 75% target. The numerical observations, intervals and reference thresholds are unchanged. See `FIGURE4_CLARIFICATION_20261016.md`.

The October 15 revision applies the reviewed notation and Chapter 6 simplifications. Dominant rank is $k$, final-probe count is $\ell$, and the risk difference is $\Delta$. Section 5 explains the general Hoeffding identity before substituting the sample-variance kernel, then proves its exact moments from two uncorrelated components. Section 6 uses one reusable one-sided inequality, removes the truncation auxiliary chain from the main component argument, and writes the paired certificate in the actual checking-query count $s$. The existing fourth-moment lemma sharpens its per-pair variance constant from 164 to 32. See `REVISION_20261015.md` for the current mathematical changes and scope.

The October 14 revision defines actual kurtosis by $K=\mu_4/\sigma^4$ and keeps the sample-variance equality exact. Known bounds enter explicitly only when evaluating a particular confidence construction. The relative scale cancels, but an operational radius still requires justified information about $K$. A radius at least one prevents the finite candidate variance upper bound through inversion; the baseline lower bound remains valid. Its original confidence constructions remain valid historical records; the current main exposition uses the sharper bound 15 where applicable. `REVISION_20261014.md` records the earlier revision.

The October 14 figure repair adds shared legends to the empirical discrimination and certification-cost plots. The legends identify method markers, interval bars, selected gate thresholds, the empirical CDF, and the original-baseline reference. Extra space above the panels keeps the data unobstructed. These legends remain in the current report; the selective-risk subtitle now uses $k$ consistently. Plotted values, intervals, axes, and source CSVs are unchanged. `FIGURE_LEGENDS_20261014.md` records that earlier presentation repair.

The revision replaces the two slide-like conceptual figures with original mathematical illustrations: sketch/basis construction, projected residual probes, query budgets, and branching ideal/realized risk models. Editable SVGs accompany the embedded high-resolution PNGs. Three measured plots retain their numerical content; two have phase codes removed from their subtitles. The old proof-map illustration and development chronology are preserved outside the compiled paper under provenance/previous_edition/.

The current exposition follows one question: under a fixed matrix--vector query budget, when is an additional subspace direction worth its construction and evaluation cost, and what can be certified about that decision? The paper now separates the mathematical framework from the empirical evidence, places the capture-failure study immediately after the allocation analysis, and closes with explicit capture, certification, and future-work limitations.

The 17 numbered result keys and their proofs, both algorithms, and six empirical findings remain. T11 now uses the sharper moment bound in simultaneous Chebyshev; T12 is the direct Cantelli component calculation; T13 has the sharper norm-prior radius. The original 81/truncation/164 derivations are preserved in `provenance/confidence_routes_before_20261015.txt`. Necessary boundary cases and empirical limitations remain, including odd sample sizes for ordinary sample variance and the even checking batch required only by disjoint pairing. The exploratory pilot rule remains explicitly defined.

## Reader and notation contract

The first figure should explain the method to a student outside the field before its equations are read. Use S for the sketch, q for attempted width, r for accepted rank, k for the dominant spectral rank, and g for a fresh probe. A trace decomposition is not a two-term matrix decomposition. Risk-mask pictures describe variance contributions, not removal of diagonal trace information. All drawn geometry and budget widths are schematic.

## Build and verification

Compile with pdfLaTeX, BibTeX, and two resolving pdfLaTeX passes. The `.tex` sources remain authoritative; `validation_manifest.json` records the latest PDF page count and checks. Figure PNGs and rendered manuscript pages are reviewed for clipping and overlap. Experiment figures are flushed before the discussion so that a figure page does not interrupt its paragraphs. Earlier validation and before versions are preserved in the dated revision records.

SOURCE_MAP.md retains the source evidence mapping. Detailed development records, including historical phase names, are deliberately kept in provenance/ rather than the paper. The September 17 source package and ZIP are unchanged. No new estimator, empirical run, oracle query, bootstrap, or threshold selection is part of this revision.

The author name is confirmed as Yit Xiaang Ztang. Confirm any required affiliation and submission format before external circulation. Scientific and mathematical review by the author remains necessary; automated and independent informal audits are not formal verification.
