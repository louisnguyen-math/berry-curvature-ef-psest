#!/bin/bash
# Rebuilds the figures. Needs pyvista, Pillow, poppler-utils and a LaTeX installation with TikZ.
# On a machine without a display: xvfb-run -a bash run_figures.sh
set -e
cd "$(dirname "$0")"
python figures/render_charge.py
python figures/render_cone_and_paths.py
python figures/render_molecules.py
python figures/trim.py
cd figures
for f in Fig1_Theory_Map Fig2_Topological_Charge Fig3_Stretched_Cone Fig4_Missing_Force Fig5_Three_Molecules; do
  pdflatex -interaction=nonstopmode $f.tex > /dev/null
  pdftoppm -r 600 -png -singlefile $f.pdf $f
done
rm -f *.aux *.log
