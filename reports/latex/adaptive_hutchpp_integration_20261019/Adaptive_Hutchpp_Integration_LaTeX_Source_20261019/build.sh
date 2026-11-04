#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error frontmatter.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error update.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error update.tex >/dev/null
python merge.py
