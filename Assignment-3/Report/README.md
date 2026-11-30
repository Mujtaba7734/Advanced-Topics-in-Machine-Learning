# ATML PA3 LaTeX scaffold

Open `main.tex` as the main document. The lettered appendices are in `appendix.tex`. The folder includes the course's `neurips_2026.sty`, an empty BibTeX file, and a `figures` directory.

## Build

- Overleaf: upload the ZIP as a new project, or upload the contents of `Report` and set `main.tex` as the main document.
- Local TeX: from this directory, run `latexmk -pdf main.tex`.
- Refresh the figures from saved data: run `python build_report_figures.py`.
  The plot inputs and their source commit are documented in
  `evidence/figure_data/README.md`.

## Fill in the report

Replace the title and author placeholders. Replace each red `#TODO` with your own writing or remove the prompt where appropriate. Add your repository link at the end of the abstract. Add your citations to `references.bib` and switch to `\draftreferencesfalse` in `main.tex` to enable the bibliography.

The PA2 sample supplies the heading order, in-section setup labels, and appendix layout. Task headings use the three PA3 topics. The cross-task discussion is optional under the PA3 handout. Keep the required evidence in the eight main pages. References and the optional appendix are outside that limit.

