# Four-box stacking report

The report uses the [official CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1%28latex%29). The class and bibliography style are unmodified. Set the author names and affiliation in the author block of [main.tex](main.tex). The current byline identifies the course and track.

## Build the PDF

Upload the complete source ZIP to Overleaf and choose main.tex with pdfLaTeX. A local TeX Live installation can build it from this directory with

~~~bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
~~~

Tectonic also works. All plot data and screenshots are local. No shell escape or network fetches are required by the document.

## Edit the draft

- [Introduction](sections/intro.tex), [method](sections/method.tex), [experiments](sections/experiments.tex) and [discussion and disclosures](sections/discussion.tex) contain the text.
- [Progression](tables/validation.tex), [component ablations](tables/ablations.tex) and [training](tables/training.tex) contain the numerical tables. The [submission code](https://github.com/Divyanshudiv/cis6280-final-project/tree/submission) includes the original validation JSONs and the analysis commands.
- The four screenshots and height traces in Figures 1 and 3 are from training layout 820026 at the fourth saved root. The inspection example is training layout 4103289 at control 600. Simulation coordinates are used for offline analysis.
- The completion plot uses the first control at which four boxes were reached. From the repository root run the following to regenerate the three plot inputs from the evaluator reports.

~~~bash
python scripts/validation_results.py --development --paired --curves report/figures
~~~
