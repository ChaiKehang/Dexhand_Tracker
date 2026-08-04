# Course project report

The report uses the official AAAI-26 camera-ready LaTeX style files from
`AuthorKit26-1.zip`:

<https://aaai.org/authorkit26-1/>

Build from this directory:

```bash
pdflatex -interaction=nonstopmode -halt-on-error course_project_report.tex
bibtex course_project_report
pdflatex -interaction=nonstopmode -halt-on-error course_project_report.tex
pdflatex -interaction=nonstopmode -halt-on-error course_project_report.tex
pdfinfo course_project_report.pdf | grep '^Pages:'
```

The complete report, including references, must remain at or below four pages.
