# Swati's Summer Research

## Current report and notation — 2026-10-22 (v2 correction)

Use the [notation-v2 report source](Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/README.md) and [versioned deliverables folder](deliverables/UROP_Final_Deliverables_20261022_Negative_U_Integrated_v2_Notation) for the current report correction. The [notation correspondence](Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/NOTATION_REGISTER.md) supplies one form for final counts, residuals, checking observations/sample variances and distinct all-pairs/disjoint-pair statistics. The [dated erratum](Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/NOTATION_ERRATA_20261022.md) acknowledges the duplicate notation on old pages 7–8 and the missed editorial check. Earlier “current” pointers and dated conclusions below are historical where they differ from this update.

Public Lean names, audited proof packages, experimental figures/data and earlier PDF/ZIP editions are preserved. The [formal-fidelity table](Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/STATEMENT_LEAN_FIDELITY.md) distinguishes the existing checked fixed-model result from older interfaces and open history/execution extensions. The completed v2 compilation, all-page notation/layout review and portable-build checks are recorded in the new edition's VALIDATION_RECORD.md. This documentation update introduces no new Lean build, theorem, experiment or oracle query. The [tracker](UROP_TRACKER.md) remains the scientific source of truth.

The latest preserved research talk is [Beamer v38](presentations/Adaptive_Hutchpp_Presentation_20261015/Beamer_v38_20261022/README.md); this report notation correction does not rewrite that deck or its audits.


RandNLA research workspace: Hutch++ trace estimation, leverage-score sampling, and TurboQuant. Start with [UROP_TRACKER.md](UROP_TRACKER.md) for the current research story, audit qualifications, and open questions.

## Current work

- [Latest research talk — Beamer v18, October 20](presentations/Adaptive_Hutchpp_Presentation_20261015/output/Adaptive_Hutchpp_Oct20_2026_Beamer_v18.pdf), [portable source ZIP](presentations/Adaptive_Hutchpp_Presentation_20261015/output/Adaptive_Hutchpp_Oct20_2026_Beamer_v18_Source.zip), and [editable LaTeX](presentations/Adaptive_Hutchpp_Presentation_20261015/Beamer_v18_20261020/main.tex).
- [Integrated detailed report — October 19](deliverables/UROP_Final_Deliverables_20261019_Integrated/Final_Detailed_Report_Integrated_20261019.pdf) and [editable manuscript project](Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261019_integrated/).
- [Allocation experiments](q_finding/) and [spectral-floor mechanism analysis](results/spectral_floor_mechanism_20261019_v4/SPECTRAL_FLOOR_MECHANISM_REPORT.md).
- [Study and meeting preparation](study/README.md).

## Where things belong

| Folder | Contents |
| --- | --- |
| [Hutch++/](Hutch++/) | Trace-estimation code, notebooks, datasets, manuscripts, and its nested Git repository |
| [leverage_score/](leverage_score/) | Row-sampling notebooks, data, and figures |
| [TurboQuant/](TurboQuant/) | Quantization notebook and reference paper |
| [q_finding/](q_finding/) | Allocation starter kit and dated V1–V3 investigations |
| [results/](results/) | Spectral-floor V4 results and manuscript integration audit |
| [lean/](lean/README.md) | Formalization project, translation plan, and validation status |
| [presentations/](presentations/README.md) | All slide editions, editable projects, and build records |
| [deliverables/](deliverables/README.md) | Final-report packages and poster versions |
| [study/](study/README.md) | Teaching packets, walkthroughs, and meeting notes |
| [references/](references/README.md) | Earlier report PDFs, plans, and reference illustrations |
| [docs/](docs/README.md) | Workspace documentation and design specifications |
| [archive/](archive/README.md) | Dated revision evidence, former root README, and cleanup records |

Keep new exports in the relevant presentation or deliverable package; keep dated revision evidence in `archive/revisions/`. Retain creation dates and version names so their provenance stays clear. Keep research code and data within their existing project folders.

`UROP_TRACKER.md`, `memory.md`, and `AGENTS.md` remain at the workspace root. Existing tooling, environments, and editor settings retain their locations.

The [October 20 cleanup record](archive/workspace_cleanup_20261020/README.md) maps every old location to its new location and includes original checksums and text backups. Earlier tracker entries and frozen audit records may use historical paths. The [former research README](archive/docs/README_before_cleanup_20261020.md) is preserved as a historical document; use the tracker for current scientific interpretations.
