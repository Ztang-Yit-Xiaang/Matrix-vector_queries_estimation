# RandNLA Lean library

## Current research report — 2026-10-22 (v4, concise)

Start with the [concise report](../deliverables/UROP_Final_Deliverables_20261022_v4_Concise/Adaptive_Hutchpp_Concise_Report_20261022_v4.pdf). Full supporting proofs are in a separate [technical supplement](../deliverables/UROP_Final_Deliverables_20261022_v4_Concise/Adaptive_Hutchpp_Technical_Supplement_20261022_v4.pdf); edit or rebuild both from the [v4 source project](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_v4_concise/README.md). Repeated setup and long study narratives have been removed from the main reading. Former internal Section 10 remains in companion records.

The [notation correspondence](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_v4_concise/NOTATION_REGISTER.md), [claim/source table](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_v4_concise/CLAIM_TO_SOURCE.md) and [validation record](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_v4_concise/VALIDATION_RECORD.md) identify the current scope and locations. Earlier editions, all data/figures and exact proof interfaces remain preserved. No experiment, bootstrap, oracle query or Lean build was run for this revision.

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
