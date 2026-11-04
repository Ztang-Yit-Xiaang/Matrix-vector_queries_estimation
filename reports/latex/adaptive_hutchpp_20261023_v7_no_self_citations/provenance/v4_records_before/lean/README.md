# RandNLA Lean library

## Current research report — 2026-10-22 (v3)

Use the [research-edition source](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_v3_research_report/README.md) and [versioned delivery](../deliverables/UROP_Final_Deliverables_20261022_v3_Research_Report) for the current report. The PDF presents the mathematical argument and concise numerical evidence. Former Section 10's internal verification material, the evidence-source catalog and development/provenance details are retained in companion records, outside the PDF.

The [notation correspondence](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_v3_research_report/NOTATION_REGISTER.md), [claim/source table](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_v3_research_report/CLAIM_TO_SOURCE.md) and [validation record](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_v3_research_report/VALIDATION_RECORD.md) accompany the source. Scientific assumptions, original-versus-paid comparisons and empirical/theoretical distinctions remain. Earlier editions, experimental data/figures, proof packages and exact public declarations are preserved. This editorial revision runs no new experiment, matrix-vector query or Lean build.

Earlier current-version pointers and dated notes below are historical where this update supersedes them. The [tracker](../UROP_TRACKER.md) remains the scientific source of truth.

The 28-lemma core audit and translation milestones below retain their recorded October 21 scope. They are not a complete inventory of later checked modules: consult the dated negative-U package and the current report fidelity table. Historical compilation statements remain historical; no public type is renamed for prose consistency.


Formal mathematics for Hutch++, leverage-score sampling, and adaptive Hutch++ research.

Start with [the translation plan](TRANSLATION_PLAN.md) and [validation status](VALIDATION.md).

The October 21 [mathematical-chain companion](../deliverables/Mathematical_Chain_20261021/Mathematical_Chain_20261021.pdf) reconstructs the current report and experimental links. Its [machine-readable register](../deliverables/Mathematical_Chain_20261021/chain_manifest.json) maps all 17 report statements and distinguishes empirical and formal proof status. The library now has 28 supporting lemmas, including eight scalar paid-policy and revised moment-envelope bridges in `RandNLA.Chain`.

Use the companion's [notation register](../deliverables/Mathematical_Chain_20261021/notation.tex) and the translation plan's **Notation contract and Lean correspondence** when moving between mathematics and Lean. Variance parameters denote σ²; final counts use ℓ; checking count s differs from the scale-observation count n_scale. Public Lean names are preserved.

## Build

Requires elan and network access on the first run. The compiler version is selected by `lean-toolchain`; dependencies are pinned by `lakefile.toml` and the generated manifest.

```sh
lake update
lake exe cache get
lake build
lake env lean Audit.lean
```

To validate the selected upstream concentration module separately:

```sh
lake build SLT.HansonWright
lake env lean UpstreamAudit.lean
```

On this machine elan is installed at `/Users/chenyixin/.elan/bin`; add that directory to your shell's PATH if `lake` is unavailable. Do not change global Lean defaults to build this project.

`RandNLA.lean` is the public import. The first modules contain deterministic accounting and risk/certification algebra. They do not yet establish the manuscript's conditional probability theorems. SLT is a pinned upstream dependency; importing this core does not import or certify all SLT modules.

See `TRANSLATION_PLAN.md` for all 17 manuscript statements, their dependencies, scope restrictions, and the separate whole-project extension tracks. No proof holes should be introduced to make planned results appear complete.
