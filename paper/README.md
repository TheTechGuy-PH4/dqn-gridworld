# Research manuscript

- `manuscript.pdf`: MotherLand Technologies research edition.
- `ieee-submission-layout.pdf`: unbranded generic IEEE conference layout reference.
- `main.tex`: primary LaTeX source; compile this in Overleaf for the branded edition.
- `submission.tex`: entry point suppressing the brand layer.
- `mltech-brand.tex`: reusable MotherLand header/colors, preserving IEEEtran geometry.
- `figures/`: vector PDF/SVG and 300-dpi PNG exports derived from verified saved results.
- `assets/`: existing transparent MotherLand logo, copied unchanged, with provenance.

The manuscript reports completed reserved assessment and known-model expectations as separate evidence types. It is not a peer-reviewed publication or an IEEE endorsement. The original course implementation was written by Phillip Hogan; revised tooling and manuscript papering involved ChatGPT assistance.

Compile from this directory with `tectonic main.tex` / `tectonic submission.tex`, or select the corresponding root document in Overleaf. Rebuild figures from the repository root using `PYTHONPATH=src python scripts/build_publication_figures.py`.

The company edition uses a top-left logo, purple/gold accents, black body text and a white page background. The unbranded entry removes header and section/link branding. A specific conference's author instructions still govern submission.

