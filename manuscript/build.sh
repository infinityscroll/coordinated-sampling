#!/bin/sh
set -eu
export SOURCE_DATE_EPOCH=1797897600
export TZ=UTC
"${PDFPY:-python3}" figures.py
for j in 1 2; do
    pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode sampling.tex > build.log || { tail -30 build.log; exit 1; }
done
grep -E 'Overfull|Underfull|Warning:|^!' sampling.log | head -30 || true
pdfinfo sampling.pdf|grep -E 'Pages|File size'
