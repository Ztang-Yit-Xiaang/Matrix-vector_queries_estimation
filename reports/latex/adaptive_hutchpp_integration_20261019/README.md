# Adaptive Hutch++ — Integrated research edition (19 Oct 2026)

## Contents

- `frontmatter.tex` — updated title, abstract, reader's guide (2 pages).
- `original_30pp.pdf` — preserved user-provided October 15 manuscript (30 pages).
- `update.tex` — authored Sections 9–13 and source map (11 pages).
- `figure1_floor_budget_map.pdf` — source vector figure supplied with V3.
- `E1_20261019_BroadSweep.txt` — user-provided broad MSE allocation results.
- `E2_20261019_UpperBounds.txt` — user-provided V2 bounds and validation.
- `E3_20261019_FloorStress.txt` — user-provided V3 floor stress report.
- `E4_20261019_Phase4_Mechanism.txt` — user-provided Phase 4 mechanism report.
- `merge.py`, `build.sh` — reproduce the integrated PDF.

## Build

Requires `pdflatex` plus standard TeX Live packages, Python 3 and `pypdf`.

```bash
bash build.sh
```

The script generates `frontmatter.pdf` and `update.pdf` and merges them with the original PDF into `../deliverables/Adaptive_Hutchpp_Integrated_Research_Report_20261019.pdf`.

## Scientific and editorial boundary

The original 30-page manuscript is preserved **verbatim** as Part I. This integrated report is a transparent PDF-level edition with a newly authored Part II, not an in-place edit of the original source tree, which was not attached. It does not claim raw checkpoint reproduction for V1–V4; numerical results are transcribed from the user-provided research summaries and the single available V3 vector figure. Four other Phase 4 figures and their CSV sources were not available locally; no replacement data or invented figures were used.

For an eventual final manuscript revision in the actual repository, reconcile the active TeX source, integrate the new sections and updated abstract into one LaTeX tree, include the remaining source-verified Phase 4 figures, and rerun the audits prior to external submission.
