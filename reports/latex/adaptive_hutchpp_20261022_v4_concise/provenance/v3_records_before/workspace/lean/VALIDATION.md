# Validation status

## Current report and notation — 2026-10-22 (v2 correction)

Use the [notation-v2 report source](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/README.md) and [versioned deliverables folder](../deliverables/UROP_Final_Deliverables_20261022_Negative_U_Integrated_v2_Notation) for the current report correction. The [notation correspondence](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/NOTATION_REGISTER.md) supplies one form for final counts, residuals, checking observations/sample variances and distinct all-pairs/disjoint-pair statistics. The [dated erratum](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/NOTATION_ERRATA_20261022.md) acknowledges the duplicate notation on old pages 7–8 and the missed editorial check. Earlier “current” pointers and dated conclusions below are historical where they differ from this update.

Public Lean names, audited proof packages, experimental figures/data and earlier PDF/ZIP editions are preserved. The [formal-fidelity table](../Hutch++/Matrix-vector_queries_estimation/reports/latex/adaptive_hutchpp_20261022_negative_u_integrated_v2_notation/STATEMENT_LEAN_FIDELITY.md) distinguishes the existing checked fixed-model result from older interfaces and open history/execution extensions. The completed v2 compilation, all-page notation/layout review and portable-build checks are recorded in the new edition's VALIDATION_RECORD.md. This documentation update introduces no new Lean build, theorem, experiment or oracle query. The [tracker](../UROP_TRACKER.md) remains the scientific source of truth.

The 28-lemma core audit and translation milestones below retain their recorded October 21 scope. They are not a complete inventory of later checked modules: consult the dated negative-U package and the current report fidelity table. Historical compilation statements remain historical; no public type is renamed for prose consistency.


Local core revalidated and extended on 2026-10-21. Selected upstream Hanson–Wright module was validated on 2026-09-24; its pins are unchanged.

## Environment and pins

- Lean 4.32.0, arm64 macOS; compiler commit `8c9756b28d64dab099da31a4c09229a9e6a2ef35`.
- SLT commit `482a1a56daf792b33afe8cf7f07f127dc0af8640` (v4.32.0 release).
- mathlib commit `81a5d257c8e410db227a6665ed08f64fea08e997`.
- Resolved dependency graph: `lake-manifest.json`.
- Historical September manuscript fingerprints: `manuscript-source.sha256`. Current requested PDF and October-revised source fingerprints: `manuscript-source-20261021.sha256` (paths relative to the research workspace root).

## Local checked results

All six modules and the public `RandNLA` import compiled. `lake env lean Audit.lean` exited successfully and inspected all 28 public lemmas on 2026-10-21. Every reported axiom belongs to `{propext, Classical.choice, Quot.sound}`; there is no `sorryAx` or custom mathematical axiom. The new module's source scan found no `sorry`, `admit`, `axiom` declaration, `native_decide`, or `unsafe` proof shortcut.

| Module | Checked lemmas | Scope |
|---|---:|---|
| `Accounting` | 5 | T1 arithmetic ledger, including reused pilot and accepted/rejected costs; not Python execution verification |
| `Projection` | 4 | Idempotent complement/basis projectors and exact trace splitting; deterministic ingredient of T2 |
| `Allocation` | 6 | T4 successful/failed risk identities and benefit criterion; T10 fallback ratio and paid improvement criterion |
| `Certification` | 2 | T9 pointwise simultaneous-bound implication and unchanged fallback; no probabilistic coverage construction yet |
| `ScaleBoundary` | 3 | T15 squared-radius algebra, first feasible integer n_scale=42 at K_scale=3 and δ_scale=1/20, and 84-probe count |
| `Chain` | 8 | Frozen binary-policy regret, net improvement/acceptance thresholds, exact positive fallback cost, and the revised scalar moment-envelope chain 15→8→32→64/s |

These are **28 supporting lemmas, not 28 manuscript theorems or a completed translation of the 17 statements**. In particular, scalar risk identities have not yet been linked to a formalized conditional MSE theorem. T15's sample-variance probability argument and square-root-radius bridge remain to be proved. T9's event probability and measurable-selection layer remain to be proved. Full T2/T3/T7/T8/T11/T12/T13/T14 probability statements remain planned, as do capture/spectral modules. Current T12 is the direct Cantelli component calculation; the old truncation route remains historical.

`Chain` moment lemmas use explicit moment/variance inequalities as hypotheses. They check the constants after those hypotheses are supplied. They do not prove the Rademacher fourth moment, nested-projector geometry, L2 triangle bound, independence, or Cantelli probability theorem. Its policy lemmas are scalar identities; conditional expectation and the acceptance-probability interpretation remain separate proof obligations.

The October 21 notation alignment changes the companion and documentation only. The translation plan now maps each retained public Lean parameter to its mathematical quantity, including variance versus standard deviation and checking probes versus scale observations. Lean declarations, assumptions, and proof bodies are unchanged; the build and axiom results above retain their original scope.

## Reproduction

Recorded successful commands on 2026-10-21:

- `lake build`: exit 0; completed successfully (3004 jobs, mostly cached dependencies).
- `lake env lean Audit.lean`: exit 0; all 28 local lemmas audited.
- Independent direct compilation and axiom audit of the eight `Chain` lemmas also passed.

Historical dependency validation on 2026-09-24:

- `lake build RandNLA SLT.HansonWright`: completed successfully (3705 build jobs, mostly cached dependencies).
- `lake build`: completed successfully (3003 build jobs, mostly cached dependencies).
- `lake env lean Audit.lean`: exit 0; all 20 local lemmas audited.
- `lake env lean UpstreamAudit.lean`: exit 0; checked the explicit and existential Hanson–Wright signatures and printed their axioms. Both depend only on `propext`, `Classical.choice`, and `Quot.sound`.

The selected upstream module and its imported dependencies are build-verified. Other SLT modules, including matrix Bernstein, were not compiled/audited in this turn. This does not certify that every external statement matches a textbook or our manuscript; those statement-level checks remain necessary when using it.

From `lean/`, run `lake build` and `lake env lean Audit.lean`. For the selected external concentration dependency, run `lake build SLT.HansonWright` and `lake env lean UpstreamAudit.lean`. Follow `TRANSLATION_PLAN.md` before adding or marking further statements complete. No experiment was rerun and no manuscript theorem was altered.
