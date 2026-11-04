# Adaptive Hutch++ — edition v7, external references only (23 October 2026)

Author: Yit Xiaang Ztang. Faculty advisor: Prof. Swati Padmanabhan.

The14-page report and35-page technical supplement remove bibliographic self-citations. All external literature references remain. Mathematical content, assumptions, results, figures and data are unchanged from released v6.

Compile locally from this directory:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
```

All typesetting inputs are local. Active sources are main.tex, concise/, supplement.tex, supplement_sections/ and references.bib. Historical uncompiled sections and provenance preserve earlier citations as dated source material, not current bibliography. Internal CLAIM_TO_SOURCE and formal-scope records remain outside the PDFs for traceability. The full U_sep proof remains in supplement Section8; its assumptions and open boundaries are unchanged. Validation is recorded separately; no new experiment, claim or Lean build. Earlier report editions and the unrelated unpublished v7 draft remain preserved.
