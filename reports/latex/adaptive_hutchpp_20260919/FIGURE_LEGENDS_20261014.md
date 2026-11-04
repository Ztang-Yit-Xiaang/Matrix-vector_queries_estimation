# Figure legend repair — October 14, 2026

Added explicit shared legends to the empirical selective-risk plot and the certification-cost/pathwise-effects plot. Both retain their original method colors, marker shapes, data coordinates, intervals, logarithmic axes, thresholds, captions, and statistical qualifications.

- The selective-risk plot identifies sample variance, both median-of-block-means variants, the bootstrap interval bars, and the selected descriptive gate thresholds.
- The cost plot identifies paid fallback, the paid oracle using offline truth, empirical selection, the interval bars in panel a, the empirical CDF in panel b, and the original unstarted baseline at ratio one. Its numeric annotations have a small white backing so the dashed line does not obscure their values.

The figure canvases include reserved space for the legends. Editable SVG and 300 dpi PNG exports are generated with the existing Python/matplotlib workflow. The manuscript's prose, mathematical statements, and captions have not been revised. In particular, the pending Section 6 simplification is not applied by this repair.

Validation compares the before/after numerical plotted artists and all eight source CSVs, checks legend bounds and separation from text/plots, and visually reviews the figures and their manuscript pages. Seven original scientific input files retain their recorded hashes. No experiment, oracle query, bootstrap sample, threshold selection, or empirical result changes.

The current detailed PDF and Overleaf package include the revised plots. Earlier editions and the pre-repair PDF are preserved in the dated revision record.
