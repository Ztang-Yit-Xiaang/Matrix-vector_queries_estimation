# Source and result map

## Writing reference

[Hutch++: Optimal Stochastic Trace Estimation](https://arxiv.org/abs/2010.09649), version 5, supplies the organizational model, not our claims or language. Its introduction/contribution framing, preliminaries, theory sections, experiments, and appendices motivate the structure. We omit an optimal-complexity/lower-bound claim because our project has not established one.

## Stable result labels and current mathematical content

The original is archived at `provenance/source_report.md`; its original assembly hash appears in `provenance/previous_edition/assembly_manifest.json`. The September 20 edition preserved all 17 proof bodies byte-for-byte. The October 14 revision clarified actual kurtosis. The October 15 revision keeps the 17 numbered result keys while simplifying T4 and T7, sharpening the moment-based T11 and T13 calculations, and replacing the main T12 truncation argument by its direct one-sided component calculation. The earlier confidence section is preserved in `provenance/confidence_routes_before_20261015.txt`; its older labels refer to the pre-revision statements. Current proof bodies are not claimed byte-identical to earlier editions.

| Original label | Manuscript source | Preserved mathematical content |
| --- | --- | --- |
| T1 | `sections/preliminaries.tex` | Rank-aware query ledger and committed cost |
| T2 | `sections/preliminaries.tex` | Conditional unbiasedness with fresh probes |
| T3 | `sections/preliminaries.tex` | Gaussian/Rademacher conditional risk |
| T4 | `sections/allocation.tex` | Successful and failed marginal transitions; zero-risk case |
| T4.1 | `sections/allocation.tex` | Ideal spectral criterion and sharp-step boundary |
| T5 | `sections/capture.tex` | Structured residual energy and square-sketch graph, split into two lemmas |
| T6 | `sections/capture.tex` | Missed direction and identical pilot transcript |
| T7 | `sections/certification.tex` | Exact sample-variance moments with actual $K=\mu_4/\sigma^4$, zero-variance branch, and full Hoeffding decomposition |
| T8 | `sections/certification.tex` | Unbiased paired difference and covariance cancellation |
| T9 | `sections/certification.tex` | Simultaneous safe acceptance; distinction from conditional-on-acceptance safety |
| T10 | `sections/certification.tex` | Paid fallback and original-baseline cost |
| T11 | `sections/confidence.tex` | Simultaneous Chebyshev radius using the existing factor 15; original 81 route preserved as history |
| T12 | `sections/confidence.tex` | Direct Cantelli bound for the individual squared-deviation component; does not control the full sample variance |
| T13 | `sections/confidence.tex` | Conditional structural-prior paired radius in $s$ queries, using per-pair constant 32; original 164 bound remains valid |
| T14 | `sections/technical.tex` | Corrected fourth-moment identity and bound |
| T15 | `sections/technical.tex` | Exact-$K$ scale-estimation boundary and explicit numerical-bound interpretation: 42 pairs / 84 probes at input 3 and failure probability 0.05 |

The original T labels are retained as stable internal LaTeX keys, while the visible result numbers follow section numbering. Current independent proof notes use the revised exposition; dated supporting records retain their original statements with revision notices.

## Empirical evidence

All six findings remain in `sections/experiments.tex`.

| Finding | Content and evidence to review |
| --- | --- |
| E1 | Frozen rank-deficient bridge and zero-oversampling mechanism; finite empirical mean minimizers, not universal optima |
| E2 | Phase 1A's 960,000-row external-certification experiment, empirical gate, eligible-path bootstrap |
| E3 | Phase 1B paid-policy mean/pathwise tradeoff; correct pooled-median distinction |
| E4 | Phase 2A covariance cancellation; the associated Phase 2B theory is moved to the confidence section |
| E5 | Recovered orientation comparison and exact coordinate missed-direction witness |
| E6 | Exploratory synthetic-data Hessian study; historical real-data claims remain qualified |

Exact repository paths for each copied report and proof note appear under `provenance_mapping` in `provenance/previous_edition/assembly_manifest.json`. The archived Markdown source retains its claim-local links, making the generic local research-record bibliography entry auditable rather than a substitute for source evidence. Internal historical study codes occur in these companion records, not the compiled paper.

## Figures

| File in `figures/` | Role | Authoritative source |
| --- | --- | --- |
| `workflow.png` and `.svg` | Illustrated construction, projection, and accounting | `figures/urop_journal_20260919/` in repository |
| `models.png` and `.svg` | Branched risk models and variance masks | Same original schematic package |
| `figure1_capture_failure.png` | Quantitative coordinate failure | `figures/urop_layout_captions_20261016/`, using the validated original data |
| `figure2_empirical_signal.png` | Quantitative Phase 1A decision rates, explicit action/method definitions and evaluation thresholds | `figures/urop_layout_captions_20261016/`, from the same validated source data |
| `figure3_certification_cost.png` | Quantitative paid-policy tradeoff, ideal-selection benchmark and explicit ECDF definition | `figures/urop_cost_labels_20261016/` |

The capture plot retains the validated scientific coordinates; its subtitle now explicitly says five dominant eigenvalues, avoiding an implication that the positive-tail matrix has rank five. The other two numerical plots have explicit method/uncertainty/reference legends and remove internal study codes; the selective-risk subtitle uses $k$. Their plotted values, intervals, reference lines, axis scales and limits are unchanged. Figure 4 uses two columns for the notes beneath its plots. Figure 4 now explicitly identifies the common candidate/baseline, the three methods, the selection-rate percentages, and the ceiling/target meanings. All eight exported source CSVs are byte-identical to their validated originals. The old proof-map artwork remains under `provenance/previous_edition/`, outside the compiled paper. The earlier GPT-polished numerical companions are not used as data figures.

## Bibliographic audit

- Meyer et al.: arXiv:2010.09649v5, the writing reference and Hutch++ background.
- Halko, Martinsson, and Tropp: SIAM Review 53(2), 217–288 (2011), DOI 10.1137/090771806; randomized range-finding context.
- Cortinovis and Kressner: Foundations of Computational Mathematics 22, 875–903 (2022), DOI 10.1007/s10208-021-09525-9; Theorem 2, equation (8), with its symmetry/nonzero/zero-diagonal assumptions.
- O'Donnell: CMU Boolean analysis lecture 16, Corollary 1.3; degree-dependent hypercontractivity. No unverified publication date is supplied.
- Local project records: unpublished reports and proof notes bundled for provenance, not externally peer-reviewed sources.

## Changes intentionally not made

No estimator change, experiment, threshold tuning, or bootstrap interval is introduced. The existing fourth-moment lemma yields a sharper norm-prior radius; this does not establish practical acceptance or complete-policy safety. The current PDF and portable sources apply the approved notation changes. Archived records retain their historical derivations; read `provenance/CORRECTION_20261015.md` for the current interpretation and `CORRECTION_20261014.md` for the earlier exact-kurtosis clarification.
